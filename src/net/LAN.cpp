/*
    Copyright 2016-2025 melonDS team

    This file is part of melonDS.

    melonDS is free software: you can redistribute it and/or modify it under
    the terms of the GNU General Public License as published by the Free
    Software Foundation, either version 3 of the License, or (at your option)
    any later version.

    melonDS is distributed in the hope that it will be useful, but WITHOUT ANY
    WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
    FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

    You should have received a copy of the GNU General Public License along
    with melonDS. If not, see http://www.gnu.org/licenses/.
*/

#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>

#ifdef __WIN32__
    #include <winsock2.h>
    #include <ws2tcpip.h>

    #define socket_t    SOCKET
    #define sockaddr_t  SOCKADDR
    #define sockaddr_in_t  SOCKADDR_IN
#else
    #include <ifaddrs.h>
    #include <unistd.h>
    #include <net/if.h>
    #include <netinet/in.h>
    #include <sys/select.h>
    #include <sys/socket.h>

    #define socket_t    int
    #define sockaddr_t  struct sockaddr
    #define sockaddr_in_t  struct sockaddr_in
    #define closesocket close
#endif

#ifndef INVALID_SOCKET
    #define INVALID_SOCKET  (socket_t)-1
#endif

#include "LAN.h"


namespace melonDS
{

const u32 kDiscoveryMagic = 0x444E414C; // LAND
const u32 kLANMagic = 0x504E414C; // LANP
const u32 kPacketMagic = 0x4946494E; // NIFI

const u32 kProtocolVersion = 1;

const u32 kLocalhost = 0x0100007F;

enum
{
    Chan_Cmd = 0,           // channel 0 -- control commands
    Chan_MP,                // channel 1 -- MP data exchange
};

enum
{
    Cmd_ClientInit = 1,     // 01 -- host->client -- init new client and assign ID
    Cmd_PlayerInfo,         // 02 -- client->host -- send client player info to host
    Cmd_PlayerList,         // 03 -- host->client -- broadcast updated player list
    Cmd_PlayerConnect,      // 04 -- both -- signal connected state (ready to receive MP frames)
    Cmd_PlayerDisconnect,   // 05 -- both -- signal disconnected state (not receiving MP frames)
    Cmd_EarlyReplies,       // 06 -- both -- this app sends and takes early replies (not in melonDS, which ignores it)
};

const int kDiscoveryPort = 7063;
const int kLANPort = 7064;

const u32 kGoodbyeTimeout = 200; // ms
const u32 kMaxFrameAge = 16; // ms, one DS frame
const u32 kMaxHostFrameAge = 500; // ms, as a host with early replies can be a frame ahead, and doesn't send one again
const u32 kMaxRequestAge = 500; // ms, longer than the usual 200 ms from one beacon to the next
const int kMaxIdleEvents = 4096; // per ProcessIdle(), more than a second of MP frames
const int kMaxClientPeers = 32; // two clients can connect to each other at the same time, and keep both connections
const int kMaxProcessTime = 25; // ms, for what is already there; a peer can send faster than it's read
const size_t kMaxHeldPackets = 16; // one request to connect per player
const int kMaxBeaconsPerPass = 64;
const size_t kMaxDiscoveredGames = 32;
const int kConnectPoll = 50; // ms between looks at whether a connection attempt is still wanted


LAN::LAN() noexcept : Inited(false)
{
    DiscoveryMutex = Platform::Mutex_Create();
    PlayersMutex = Platform::Mutex_Create();

    DiscoverySocket = INVALID_SOCKET;
    DiscoveryLastTick = 0;

    Active = false;
    IsHost = false;
    Host = nullptr;
    //Lag = false;

    memset(RemotePeers, 0, sizeof(RemotePeers));
    memset(Players, 0, sizeof(Players));
    NumPlayers = 0;
    MaxPlayers = 0;

    ConnectedBitmask = 0;
    EarlyReplyPeers = 0;
    LastCmdTime = 0;
    PrevCmdTime = 0;
    SkipHostFrames = false;

    LastHostID = -1;
    LastHostPeer = nullptr;

    FrameCount = 0;

    // TODO make this somewhat nicer
    if (enet_initialize() != 0)
    {
        Platform::Log(Platform::LogLevel::Error, "LAN: failed to initialize enet\n");
        return;
    }

    Platform::Log(Platform::LogLevel::Info, "LAN: enet initialized\n");
    Inited = true;
}

LAN::~LAN() noexcept
{
    EndSession();
    EndDiscovery();

    Inited = false;
    enet_deinitialize();

    Platform::Mutex_Free(DiscoveryMutex);
    Platform::Mutex_Free(PlayersMutex);

    Platform::Log(Platform::LogLevel::Info, "LAN: enet deinitialized\n");
}


std::map<u32, LAN::DiscoveryData> LAN::GetDiscoveryList()
{
    Platform::Mutex_Lock(DiscoveryMutex);
    auto ret = DiscoveryList;
    Platform::Mutex_Unlock(DiscoveryMutex);
    return ret;
}

std::vector<LAN::Player> LAN::GetPlayerList()
{
    Platform::Mutex_Lock(PlayersMutex);

    std::vector<Player> ret;
    for (int i = 0; i < 16; i++)
    {
        if (Players[i].Status == Player_None) continue;

        // make a copy of the player entry, fix up the address field
        Player newp = Players[i];
        if (newp.ID == MyPlayer.ID)
        {
            newp.IsLocalPlayer = true;
            newp.Address = kLocalhost;
        }
        else
        {
            newp.IsLocalPlayer = false;
            if (newp.Status == Player_Host)
                newp.Address = HostAddress;
        }

        ret.push_back(newp);
    }

    Platform::Mutex_Unlock(PlayersMutex);
    return ret;
}


bool LAN::StartDiscovery()
{
    if (!Inited) return false;
    EndDiscovery();

    int res;

    DiscoverySocket = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (DiscoverySocket < 0)
    {
        DiscoverySocket = INVALID_SOCKET;
        return false;
    }

    sockaddr_in_t saddr;
    memset(&saddr, 0, sizeof(saddr));
    saddr.sin_family = AF_INET;
    saddr.sin_addr.s_addr = htonl(INADDR_ANY);
    saddr.sin_port = htons(kDiscoveryPort);
    res = bind(DiscoverySocket, (const sockaddr_t*)&saddr, sizeof(saddr));
    if (res < 0)
    {
        closesocket(DiscoverySocket);
        DiscoverySocket = INVALID_SOCKET;
        return false;
    }

    int opt_true = 1;
    res = setsockopt(DiscoverySocket, SOL_SOCKET, SO_BROADCAST, (const char*)&opt_true, sizeof(int));
    if (res < 0)
    {
        closesocket(DiscoverySocket);
        DiscoverySocket = INVALID_SOCKET;
        return false;
    }

    DiscoveryLastTick = (u32)Platform::GetMSCount();
    DiscoveryList.clear();

    Active = true;
    return true;
}

void LAN::EndDiscovery()
{
    if (!Inited) return;

    if (DiscoverySocket != INVALID_SOCKET)
    {
        closesocket(DiscoverySocket);
        DiscoverySocket = INVALID_SOCKET;
    }

    if (!Host)
        Active = false;
}

bool LAN::StartHost(const char* playername, int numplayers)
{
    if (!Inited) return false;
    if (numplayers < 2 || numplayers > 16) return false;
    EndSession();

    ENetAddress addr;
    addr.host = ENET_HOST_ANY;
    addr.port = kLANPort;

    Host = enet_host_create(&addr, 16, 2, 0, 0);
    if (!Host)
    {
        return false;
    }

    Platform::Mutex_Lock(PlayersMutex);

    Player* player = &Players[0];
    memset(player, 0, sizeof(Player));
    player->ID = 0;
    strncpy(player->Name, playername, 31);
    player->Status = Player_Host;
    player->Address = kLocalhost;
    NumPlayers = 1;
    MaxPlayers = numplayers;
    memcpy(&MyPlayer, player, sizeof(Player));

    Platform::Mutex_Unlock(PlayersMutex);

    HostAddress = kLocalhost;
    LastHostID = -1;
    LastHostPeer = nullptr;

    Active = true;
    IsHost = true;

    if (!StartDiscovery())
        Platform::Log(Platform::LogLevel::Warn, "LAN: other players can't find this game, they can only join by address\n");
    return true;
}

bool LAN::ReadClientInit(const ENetEvent& event)
{
    const u8* data = event.packet->data;
    if (event.channelID != Chan_Cmd) return false;
    if (event.packet->dataLength != 11) return false;
    if (data[0] != Cmd_ClientInit) return false;

    u32 magic = data[1] | (data[2] << 8) | (data[3] << 16) | (data[4] << 24);
    u32 version = data[5] | (data[6] << 8) | (data[7] << 16) | (data[8] << 24);
    if (magic != kLANMagic) return false;
    if (version != kProtocolVersion) return false;

    // the host is player 0
    if (data[9] < 1 || data[9] > 15) return false;
    if (data[10] > 16) return false;

    MyPlayer.ID = data[9];
    MaxPlayers = data[10];
    return true;
}

// Whether port 7064 at [player]'s address is the session host's own
bool LAN::IsOnHostDevice(const Player& player) const
{
    return player.Address == HostAddress || (player.Address & 0xFF) == 127;
}

bool LAN::HasLinkTo(const Player& player) const
{
    for (size_t i = 0; i < Host->peerCount; i++)
    {
        const ENetPeer& peer = Host->peers[i];
        if (peer.data == &player && peer.state != ENET_PEER_STATE_DISCONNECTED) return true;
    }
    return false;
}

void LAN::ConnectToClients()
{
    for (int i = 0; i < 16; i++)
    {
        Player& player = Players[i];
        if (i == MyPlayer.ID || player.Status != Player_Client) continue;
        if (IsOnHostDevice(player) || HasLinkTo(player)) continue;

        ENetAddress addr;
        addr.host = player.Address;
        addr.port = kLANPort;
        ENetPeer* peer = enet_host_connect(Host, &addr, 2, 0);
        if (peer)
            peer->data = &player;
        else
            Platform::Log(Platform::LogLevel::Warn, "LAN: no connection left for player %d\n", i);
    }
}

bool LAN::StartClient(const char* playername, const char* host, const std::function<bool()>& isCancelled)
{
    if (!Inited) return false;
    EndSession();

    ENetAddress addr;
    if (enet_address_set_host(&addr, host) != 0) return false;
    addr.port = kLANPort;

    // other clients connect to this port; when another copy on this device has it, any port still reaches the host
    ENetAddress ownaddr;
    ownaddr.host = ENET_HOST_ANY;
    ownaddr.port = kLANPort;
    Host = enet_host_create(&ownaddr, kMaxClientPeers, 2, 0, 0);
    if (!Host)
        Host = enet_host_create(nullptr, kMaxClientPeers, 2, 0, 0);
    if (!Host)
    {
        return false;
    }

    ENetPeer* peer = enet_host_connect(Host, &addr, 2, 0);
    if (!peer)
    {
        enet_host_destroy(Host);
        Host = nullptr;
        return false;
    }

    Platform::Mutex_Lock(PlayersMutex);

    Player* player = &MyPlayer;
    memset(player, 0, sizeof(Player));
    player->ID = 0;
    strncpy(player->Name, playername, 31);
    player->Status = Player_Connecting;

    Platform::Mutex_Unlock(PlayersMutex);

    ENetEvent event;
    int conn = 0;
    u32 starttick = (u32)Platform::GetMSCount();
    const int conntimeout = 5000;
    for (;;)
    {
        u32 curtick = (u32)Platform::GetMSCount();
        if (curtick < starttick) break;
        int timeout = conntimeout - (int)(curtick - starttick);
        if (timeout < 0) break;
        if (isCancelled && isCancelled()) break;
        int res = enet_host_service(Host, &event, std::min(timeout, kConnectPoll));
        if (res < 0) break;
        if (res > 0)
        {
            // this port is open to others too, and only the host counts here
            if (event.peer != peer)
            {
                if (event.type == ENET_EVENT_TYPE_RECEIVE)
                    enet_packet_destroy(event.packet);
                else if (event.type == ENET_EVENT_TYPE_CONNECT)
                    enet_peer_disconnect(event.peer, 0);
                continue;
            }

            if (conn == 0 && event.type == ENET_EVENT_TYPE_CONNECT)
            {
                conn = 1;
            }
            else if (conn == 1 && event.type == ENET_EVENT_TYPE_RECEIVE)
            {
                bool good = ReadClientInit(event);
                enet_packet_destroy(event.packet);
                if (!good) continue;

                // send player information
                u8 cmd[9+sizeof(Player)];
                cmd[0] = Cmd_PlayerInfo;
                cmd[1] = (u8)kLANMagic;
                cmd[2] = (u8)(kLANMagic >> 8);
                cmd[3] = (u8)(kLANMagic >> 16);
                cmd[4] = (u8)(kLANMagic >> 24);
                cmd[5] = (u8)kProtocolVersion;
                cmd[6] = (u8)(kProtocolVersion >> 8);
                cmd[7] = (u8)(kProtocolVersion >> 16);
                cmd[8] = (u8)(kProtocolVersion >> 24);
                memcpy(&cmd[9], &MyPlayer, sizeof(Player));
                ENetPacket* pkt = enet_packet_create(cmd, 9+sizeof(Player), ENET_PACKET_FLAG_RELIABLE);
                enet_peer_send(event.peer, Chan_Cmd, pkt);
                SendEarlyReplySupport(event.peer);

                conn = 2;
                break;
            }
            else if (event.type == ENET_EVENT_TYPE_RECEIVE)
            {
                enet_packet_destroy(event.packet);
            }
            else if (event.type == ENET_EVENT_TYPE_DISCONNECT)
            {
                conn = 0;
                break;
            }
        }
    }

    if (conn != 2)
    {
        DisconnectPeers();
        enet_host_destroy(Host);
        Host = nullptr;
        return false;
    }

    HostAddress = addr.host;
    LastHostID = -1;
    LastHostPeer = nullptr;
    RemotePeers[0] = peer;
    peer->data = &Players[0];

    Active = true;
    IsHost = false;
    return true;
}

void LAN::EndSession()
{
    if (!Active) return;
    if (IsHost) EndDiscovery();

    Active = false;

    while (!RXQueue.empty())
    {
        ENetPacket* packet = RXQueue.front();
        RXQueue.pop();
        enet_packet_destroy(packet);
    }

    if (Host)
    {
        DisconnectPeers();
        enet_host_destroy(Host);
        Host = nullptr;
    }

    Platform::Mutex_Lock(PlayersMutex);
    memset(Players, 0, sizeof(Players));
    NumPlayers = 0;
    Platform::Mutex_Unlock(PlayersMutex);

    memset(RemotePeers, 0, sizeof(RemotePeers));
    LastHostPeer = nullptr;
    ConnectedBitmask = 0;
    EarlyReplyPeers = 0;
    IsHost = false;
}

void LAN::DisconnectPeers()
{
    int waiting = 0;
    for (size_t i = 0; i < Host->peerCount; i++)
    {
        ENetPeer* peer = &Host->peers[i];
        if (peer->state == ENET_PEER_STATE_CONNECTED)
            waiting++;
        enet_peer_disconnect(peer, 0);
    }

    // without this the goodbye is never sent, and the other players only notice after a timeout
    u32 start = (u32)Platform::GetMSCount();
    u32 elapsed = 0;
    ENetEvent event;
    while (waiting > 0 && elapsed < kGoodbyeTimeout && enet_host_service(Host, &event, kGoodbyeTimeout - elapsed) > 0)
    {
        if (event.type == ENET_EVENT_TYPE_RECEIVE)
            enet_packet_destroy(event.packet);
        else if (event.type == ENET_EVENT_TYPE_DISCONNECT)
            waiting--;
        elapsed = (u32)Platform::GetMSCount() - start;
    }
}


void LAN::ProcessDiscovery()
{
    if (DiscoverySocket == INVALID_SOCKET)
        return;

    u32 tick = (u32)Platform::GetMSCount();
    if ((tick - DiscoveryLastTick) < 1000)
        return;

    DiscoveryLastTick = tick;

    if (IsHost)
    {
        // advertise this LAN session over the network

        DiscoveryData beacon;
        memset(&beacon, 0, sizeof(beacon));
        beacon.Magic = kDiscoveryMagic;
        beacon.Version = kProtocolVersion;
        beacon.Tick = tick;
        snprintf(beacon.SessionName, 64, "%s's game", MyPlayer.Name);
        beacon.NumPlayers = NumPlayers;
        beacon.MaxPlayers = MaxPlayers;
        beacon.Status = 0; // TODO

        sockaddr_in_t saddr;
        memset(&saddr, 0, sizeof(saddr));
        saddr.sin_family = AF_INET;
        saddr.sin_addr.s_addr = htonl(INADDR_BROADCAST);
        saddr.sin_port = htons(kDiscoveryPort);

        sendto(DiscoverySocket, (const char*)&beacon, sizeof(beacon), 0, (const sockaddr_t*)&saddr, sizeof(saddr));

#ifndef __WIN32__
        // that one only goes to the network the internet is on; a phone's own hotspot is another one.
        // a client that gets both takes the first, as they have the same tick

        struct ifaddrs* interfaces = nullptr;
        if (getifaddrs(&interfaces) != 0)
            return;

        for (struct ifaddrs* i = interfaces; i; i = i->ifa_next)
        {
            if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET) continue;
            if (!(i->ifa_flags & IFF_UP) || !(i->ifa_flags & IFF_BROADCAST) || !i->ifa_broadaddr) continue;

            saddr.sin_addr = ((const sockaddr_in_t*)i->ifa_broadaddr)->sin_addr;
            sendto(DiscoverySocket, (const char*)&beacon, sizeof(beacon), 0, (const sockaddr_t*)&saddr, sizeof(saddr));
        }

        freeifaddrs(interfaces);
#endif
    }
    else
    {
        Platform::Mutex_Lock(DiscoveryMutex);

        // listen for LAN sessions

        fd_set fd;
        struct timeval tv;
        for (int i = 0; i < kMaxBeaconsPerPass; i++)
        {
            FD_ZERO(&fd); FD_SET(DiscoverySocket, &fd);
            tv.tv_sec = 0; tv.tv_usec = 0;
            if (select(DiscoverySocket+1, &fd, nullptr, nullptr, &tv) <= 0)
                break;

            DiscoveryData beacon;
            sockaddr_in_t raddr;
            socklen_t ralen = sizeof(raddr);

            int rlen = recvfrom(DiscoverySocket, (char*)&beacon, sizeof(beacon), 0, (sockaddr_t*)&raddr, &ralen);
            if (rlen < (int)sizeof(beacon)) continue;
            if (beacon.Magic != kDiscoveryMagic) continue;
            if (beacon.Version != kProtocolVersion) continue;
            if (beacon.MaxPlayers > 16) continue;
            if (beacon.NumPlayers > beacon.MaxPlayers) continue;

            u32 key = ntohl(raddr.sin_addr.s_addr);

            if (DiscoveryList.find(key) != DiscoveryList.end())
            {
                if (beacon.Tick <= DiscoveryList[key].Tick)
                    continue;
            }
            else if (DiscoveryList.size() >= kMaxDiscoveredGames)
                continue;

            beacon.Magic = tick;
            beacon.SessionName[63] = '\0';
            DiscoveryList[key] = beacon;
        }

        // cleanup: remove hosts that haven't given a sign of life in the last 5 seconds

        std::vector<u32> deletelist;

        for (const auto& [key, data] : DiscoveryList)
        {
            u32 age = tick - data.Magic;
            if (age < 5000) continue;

            deletelist.push_back(key);
        }

        for (const auto& key : deletelist)
        {
            DiscoveryList.erase(key);
        }

        Platform::Mutex_Unlock(DiscoveryMutex);
    }
}

void LAN::HostUpdatePlayerList()
{
    u8 cmd[2+sizeof(Players)];
    cmd[0] = Cmd_PlayerList;
    cmd[1] = (u8)NumPlayers;
    memcpy(&cmd[2], Players, sizeof(Players));
    ENetPacket* pkt = enet_packet_create(cmd, 2+sizeof(Players), ENET_PACKET_FLAG_RELIABLE);
    enet_host_broadcast(Host, Chan_Cmd, pkt);
}

void LAN::ClientUpdatePlayerList()
{
}

void LAN::ProcessHostEvent(ENetEvent& event)
{
    switch (event.type)
    {
    case ENET_EVENT_TYPE_CONNECT:
        {
            if ((NumPlayers >= MaxPlayers) || (NumPlayers >= 16))
            {
                // game is full, reject connection
                enet_peer_disconnect(event.peer, 0);
                break;
            }

            // client connected; assign player number

            int id;
            for (id = 0; id < 16; id++)
            {
                if (id >= NumPlayers) break;
                if (Players[id].Status == Player_None) break;
            }

            if (id < 16)
            {
                u8 cmd[11];
                cmd[0] = Cmd_ClientInit;
                cmd[1] = (u8)kLANMagic;
                cmd[2] = (u8)(kLANMagic >> 8);
                cmd[3] = (u8)(kLANMagic >> 16);
                cmd[4] = (u8)(kLANMagic >> 24);
                cmd[5] = (u8)kProtocolVersion;
                cmd[6] = (u8)(kProtocolVersion >> 8);
                cmd[7] = (u8)(kProtocolVersion >> 16);
                cmd[8] = (u8)(kProtocolVersion >> 24);
                cmd[9] = (u8)id;
                cmd[10] = MaxPlayers;
                ENetPacket* pkt = enet_packet_create(cmd, 11, ENET_PACKET_FLAG_RELIABLE);
                enet_peer_send(event.peer, Chan_Cmd, pkt);

                Platform::Mutex_Lock(PlayersMutex);

                // the slot's last player left its name here
                memset(&Players[id], 0, sizeof(Player));
                Players[id].ID = id;
                Players[id].Status = Player_Connecting;
                Players[id].Address = event.peer->address.host;
                event.peer->data = &Players[id];
                NumPlayers++;

                Platform::Mutex_Unlock(PlayersMutex);

                RemotePeers[id] = event.peer;
            }
            else
            {
                // ???
                enet_peer_disconnect(event.peer, 0);
            }
        }
        break;

    case ENET_EVENT_TYPE_DISCONNECT:
        {
            Player* player = (Player*)event.peer->data;
            if (!player) break;
            event.peer->data = nullptr;

            ConnectedBitmask &= ~(1 << player->ID);
            EarlyReplyPeers &= ~(1 << player->ID);

            int id = player->ID;
            RemotePeers[id] = nullptr;

            player->ID = 0;
            player->Status = Player_None;
            NumPlayers--;

            // broadcast updated player list
            HostUpdatePlayerList();
        }
        break;

    case ENET_EVENT_TYPE_RECEIVE:
        {
            if (event.packet->dataLength < 1)
            {
                enet_packet_destroy(event.packet);
                break;
            }

            u8* data = (u8*)event.packet->data;
            switch (data[0])
            {
            case Cmd_PlayerInfo: // client sending player info
                {
                    if (event.packet->dataLength != (9+sizeof(Player))) break;

                    u32 magic = data[1] | (data[2] << 8) | (data[3] << 16) | (data[4] << 24);
                    u32 version = data[5] | (data[6] << 8) | (data[7] << 16) | (data[8] << 24);
                    if ((magic != kLANMagic) || (version != kProtocolVersion))
                    {
                        enet_peer_disconnect(event.peer, 0);
                        break;
                    }

                    Player player;
                    memcpy(&player, &data[9], sizeof(Player));
                    player.Name[31] = '\0';

                    Player* hostside = (Player*)event.peer->data;
                    if (!hostside || player.ID != hostside->ID)
                    {
                        enet_peer_disconnect(event.peer, 0);
                        break;
                    }

                    Platform::Mutex_Lock(PlayersMutex);

                    player.Status = Player_Client;
                    player.Address = event.peer->address.host;
                    player.IsLocalPlayer = false;
                    player.Ping = 0;
                    memcpy(hostside, &player, sizeof(Player));

                    Platform::Mutex_Unlock(PlayersMutex);

                    // broadcast updated player list
                    HostUpdatePlayerList();
                    SendEarlyReplySupport(event.peer);
                    SendConnectedState(event.peer);
                }
                break;

            case Cmd_PlayerConnect: // player connected
                {
                    if (event.packet->dataLength != 1) break;
                    Player* player = (Player*)event.peer->data;
                    if (!player) break;

                    ConnectedBitmask |= (1 << player->ID);
                }
                break;

            case Cmd_PlayerDisconnect: // player disconnected
                {
                    if (event.packet->dataLength != 1) break;
                    Player* player = (Player*)event.peer->data;
                    if (!player) break;

                    ConnectedBitmask &= ~(1 << player->ID);
                }
                break;

            case Cmd_EarlyReplies: // player's app knows early replies
                {
                    if (event.packet->dataLength != 1) break;
                    Player* player = (Player*)event.peer->data;
                    if (!player) break;

                    EarlyReplyPeers |= (1 << player->ID);
                }
                break;
            }

            enet_packet_destroy(event.packet);
        }
        break;
    case ENET_EVENT_TYPE_NONE:
        break;
    }
}

void LAN::ReadPlayerList(const u8* data)
{
    memcpy(Players, data, sizeof(Players));
    for (int i = 0; i < 16; i++)
    {
        Player& player = Players[i];
        // checked as a number first, since the enum can't hold every value
        u32 status;
        memcpy(&status, &data[i * sizeof(Player) + offsetof(Player, Status)], sizeof(status));
        player.Status = (status <= Player_Disconnected) ? (PlayerStatus)status : Player_None;

        // the rest of the code uses the ID as an index
        player.ID = i;
        player.Name[31] = '\0';
        player.IsLocalPlayer = false;
        player.Ping = 0;
    }
}

void LAN::SendConnectedState(ENetPeer* peer)
{
    if (!(ConnectedBitmask & (1 << MyPlayer.ID))) return;

    u8 cmd = Cmd_PlayerConnect;
    ENetPacket* pkt = enet_packet_create(&cmd, 1, ENET_PACKET_FLAG_RELIABLE);
    enet_peer_send(peer, Chan_Cmd, pkt);
}

void LAN::SendEarlyReplySupport(ENetPeer* peer)
{
    u8 cmd = Cmd_EarlyReplies;
    ENetPacket* pkt = enet_packet_create(&cmd, 1, ENET_PACKET_FLAG_RELIABLE);
    enet_peer_send(peer, Chan_Cmd, pkt);

    // commands sent reliably make ENet measure the round trip all the time, and after slow ones it would drop
    // a part of the other frames
    peer->packetThrottleDeceleration = 0;
}

void LAN::ProcessClientEvent(ENetEvent& event)
{
    switch (event.type)
    {
    case ENET_EVENT_TYPE_CONNECT:
        {
            // a direct connection with another client, which this one asked for or the other one

            Player* player = (Player*)event.peer->data;
            for (int i = 0; i < 16 && !player; i++)
            {
                if (i == MyPlayer.ID) continue;
                if (Players[i].Status != Player_Client) continue;

                if (Players[i].Address == event.peer->address.host)
                    player = &Players[i];
            }

            if (!player)
            {
                enet_peer_disconnect(event.peer, 0);
                break;
            }

            RemotePeers[player->ID] = event.peer;
            event.peer->data = player;
            SendEarlyReplySupport(event.peer);
            SendConnectedState(event.peer);
        }
        break;

    case ENET_EVENT_TYPE_DISCONNECT:
        {
            Player* player = (Player*)event.peer->data;
            if (!player) break;
            event.peer->data = nullptr;

            int id = player->ID;
            // the other one of two connections with the same client may still be there
            if (RemotePeers[id] != event.peer) break;

            ConnectedBitmask &= ~(1 << id);
            EarlyReplyPeers &= ~(1 << id);
            RemotePeers[id] = nullptr;

            // whether another client is still in the session is the host's to say
            if (id != 0) break;

            Platform::Mutex_Lock(PlayersMutex);
            player->Status = Player_Disconnected;
            Platform::Mutex_Unlock(PlayersMutex);

            ClientUpdatePlayerList();
        }
        break;

    case ENET_EVENT_TYPE_RECEIVE:
        {
            if (event.packet->dataLength < 1)
            {
                enet_packet_destroy(event.packet);
                break;
            }

            u8* data = (u8*)event.packet->data;
            switch (data[0])
            {
            case Cmd_PlayerList: // host sending player list
                {
                    if (event.peer != RemotePeers[0]) break;
                    if (event.packet->dataLength != (2+sizeof(Players))) break;
                    if (data[1] > 16) break;

                    Platform::Mutex_Lock(PlayersMutex);
                    NumPlayers = data[1];
                    ReadPlayerList(&data[2]);
                    Platform::Mutex_Unlock(PlayersMutex);

                    ConnectToClients();
                }
                break;

            case Cmd_PlayerConnect: // player connected
                {
                    if (event.packet->dataLength != 1) break;
                    Player* player = (Player*)event.peer->data;
                    if (!player) break;

                    ConnectedBitmask |= (1 << player->ID);
                }
                break;

            case Cmd_PlayerDisconnect: // player disconnected
                {
                    if (event.packet->dataLength != 1) break;
                    Player* player = (Player*)event.peer->data;
                    if (!player) break;

                    ConnectedBitmask &= ~(1 << player->ID);
                }
                break;

            case Cmd_EarlyReplies: // player's app knows early replies
                {
                    if (event.packet->dataLength != 1) break;
                    Player* player = (Player*)event.peer->data;
                    if (!player) break;

                    EarlyReplyPeers |= (1 << player->ID);
                }
                break;
            }

            enet_packet_destroy(event.packet);
        }
        break;
    case ENET_EVENT_TYPE_NONE:
        break;
    }
}

void LAN::ProcessEvent(ENetEvent& event)
{
    if (IsHost)
        ProcessHostEvent(event);
    else
        ProcessClientEvent(event);
}

bool LAN::IsMPFrameGood(const ENetEvent& event) const
{
    const ENetPacket* packet = event.packet;
    const Player* sender = (const Player*)event.peer->data;
    if (!sender || packet->dataLength < sizeof(MPPacketHeader)) return false;

    // the player's place in the list, as the ID in it comes from the network
    const MPPacketHeader* header = (const MPPacketHeader*)packet->data;
    return header->Magic == kPacketMagic && header->SenderID == (u32)(sender - Players) && header->SenderID != (u32)MyPlayer.ID;
}

void LAN::KeepEarlyReply(const ENetPacket* packet)
{
    const MPPacketHeader* header = (const MPPacketHeader*)packet->data;
    const u32 aid = header->Type >> 16;
    const size_t len = packet->dataLength - sizeof(MPPacketHeader);
    if (aid < 1 || aid > 15 || header->Length != len || len <= sizeof(u64) || len > sizeof(u64) + 1024) return;

    const u8* data = &packet->data[sizeof(MPPacketHeader)];
    EarlyReply& reply = EarlyReplies[aid];
    u64 lastcmd;
    memcpy(&lastcmd, data, sizeof(u64));
    // they can overtake each other
    if (!reply.Data.empty() && lastcmd == reply.LastCmd && header->Timestamp < reply.Timestamp) return;

    reply.LastCmd = lastcmd;
    reply.Timestamp = header->Timestamp;
    reply.SenderID = (int)header->SenderID;
    reply.Data.assign(data + sizeof(u64), data + len);
}

u16 LAN::TakeEarlyReplies(u8* packets, u16 aidmask, u16& sendermask)
{
    u16 ret = 0;
    for (int aid = 1; aid < 16; aid++)
    {
        EarlyReply& reply = EarlyReplies[aid];
        if (!(aidmask & (1 << aid)) || reply.Data.empty()) continue;
        // only if the client had it ready when the command was sent, and has seen every command before it
        if (reply.LastCmd != PrevCmdTime || reply.Timestamp > LastCmdTime) continue;

        memcpy(&packets[(aid-1)*1024], reply.Data.data(), reply.Data.size());
        reply.Data.clear();
        sendermask |= (1 << reply.SenderID);
        ret |= (1 << aid);
    }
    return ret;
}

// Whether [packet] is a DS's request to connect to another one: authentication (its first step) or association
static bool IsConnectRequest(const ENetPacket* packet)
{
    const MPPacketHeader* header = (const MPPacketHeader*)packet->data;
    const size_t body = 12 + 24;
    if (header->Type != 0 || packet->dataLength < sizeof(MPPacketHeader) + body + 4) return false;

    const u8* frame = &packet->data[sizeof(MPPacketHeader)];
    u8 frametype = frame[12] & 0xFC;
    return frametype == 0x00 || (frametype == 0xB0 && frame[body + 2] == 1);
}

// 0 = per-frame processing of events and eventual misc. frame
// 1 = checking if a misc. frame has arrived
// 2 = waiting for a MP frame
void LAN::ProcessLAN(int type, int timeout)
{
    if (!Host) return;
    SkipHostFrames = false;

    u32 time_last = (u32)Platform::GetMSCount();

    // see if we have queued packets already, get rid of the stale ones
    // any incoming packet should be consumed by the core quickly, so if
    // they've been sitting in the queue for more than one frame's time,
    // we can assume they're stale
    while (!RXQueue.empty())
    {
        ENetPacket* enetpacket = RXQueue.front();
        MPPacketHeader* header = (MPPacketHeader*)&enetpacket->data[0];
        u32 packettime = header->Magic;

        // a DS that waits for players only listens for some ms after each beacon, and all of that can be over within one frame here
        u32 maxage = kMaxFrameAge;
        if (IsConnectRequest(enetpacket)) maxage = kMaxRequestAge;
        else if (header->Type == 1 || header->Type == 3) maxage = kMaxHostFrameAge;
        if ((packettime > time_last) || (packettime < (time_last - maxage)))
        {
            RXQueue.pop();
            enet_packet_destroy(enetpacket);
        }
        else
        {
            // we got a packet, depending on what the caller wants we might be able to return now
            if (type == 2) return;
            if (type == 1)
            {
                // if looking for a misc. frame, we shouldn't be receiving a MP frame
                if (header->Type == 0)
                    return;

                RXQueue.pop();
                enet_packet_destroy(enetpacket);
            }

            break;
        }
    }

    const u32 start = (u32)Platform::GetMSCount();
    const u32 limit = (type == 2) ? timeout : kMaxProcessTime;
    int wait = (type == 2) ? timeout : 0;

    ENetEvent event;
    while (enet_host_service(Host, &event, wait) > 0)
    {
        if (event.type == ENET_EVENT_TYPE_RECEIVE && event.channelID == Chan_MP)
        {
            MPPacketHeader* header = (MPPacketHeader*)&event.packet->data[0];

            const u32 frametype = IsMPFrameGood(event) ? (header->Type & 0xFFFF) : 0xFFFF;
            if (frametype == 4)
            {
                KeepEarlyReply(event.packet);
                enet_packet_destroy(event.packet);
                if (type == 2) return;
            }
            // a reply is no misc. frame: the host had the early one, and didn't wait for this one
            else if (frametype == 0xFFFF || (frametype == 2 && type == 1))
            {
                enet_packet_destroy(event.packet);
            }
            else
            {
                // mark this packet with the time it was received
                header->Magic = (u32)Platform::GetMSCount();

                event.packet->userData = event.peer;
                RXQueue.push(event.packet);

                // return now -- if we are receiving MP frames, if we keep going
                // we'll consume too many even if we have no timeout set
                return;
            }
        }
        else
        {
            ProcessEvent(event);
        }

        const u32 elapsed = (u32)Platform::GetMSCount() - start;
        if (elapsed >= limit) return;
        if (type == 2)
            wait = (int)(limit - elapsed);
    }
}

void LAN::Process()
{
    if (!Active) return;

    ProcessDiscovery();
    ProcessLAN(0);

    FrameCount++;
    if (FrameCount >= 60)
    {
        FrameCount = 0;

        UpdatePings();
    }
}

bool LAN::KeepWhilePaused(ENetPacket* packet, int& numcmds)
{
    MPPacketHeader* header = (MPPacketHeader*)packet->data;
    if (SkipHostFrames || (header->Type != 1 && header->Type != 3)) return false;
    if (header->Type == 1 && ++numcmds > 1)
    {
        // the host got no reply to the one before this, so it knows that this DS doesn't answer
        SkipHostFrames = true;
        return false;
    }

    // the pause doesn't make it stale
    header->Magic = (u32)Platform::GetMSCount();
    return true;
}

void LAN::ProcessIdle(bool ispaused)
{
    if (!Active) return;

    int numcmds = 0;
    const bool wasskipping = SkipHostFrames;
    SkipHostFrames = false;
    for (size_t i = RXQueue.size(); i > 0; i--)
    {
        ENetPacket* packet = RXQueue.front();
        RXQueue.pop();
        if (ispaused && KeepWhilePaused(packet, numcmds))
            RXQueue.push(packet);
        else
            enet_packet_destroy(packet);
    }
    SkipHostFrames |= wasskipping;

    ProcessDiscovery();
    if (!Host) return;

    ENetEvent event;
    for (int i = 0; i < kMaxIdleEvents && enet_host_service(Host, &event, 0) > 0; i++)
    {
        if (event.type == ENET_EVENT_TYPE_RECEIVE && event.channelID == Chan_MP)
        {
            if (ispaused && IsMPFrameGood(event) && KeepWhilePaused(event.packet, numcmds))
            {
                event.packet->userData = event.peer;
                RXQueue.push(event.packet);
            }
            else
                enet_packet_destroy(event.packet);
        }
        else
            ProcessEvent(event);
    }

    UpdatePings();
}

void LAN::UpdatePings()
{
    Platform::Mutex_Lock(PlayersMutex);

    for (int i = 0; i < 16; i++)
    {
        if (Players[i].Status == Player_None) continue;
        if (i == MyPlayer.ID) continue;
        if (!RemotePeers[i]) continue;

        Players[i].Ping = RemotePeers[i]->roundTripTime;
    }

    Platform::Mutex_Unlock(PlayersMutex);
}


void LAN::Begin(int inst)
{
    if (!Host) return;

    ConnectedBitmask |= (1 << MyPlayer.ID);
    LastHostID = -1;
    LastHostPeer = nullptr;
    LastCmdTime = 0;
    PrevCmdTime = 0;
    for (EarlyReply& reply : EarlyReplies)
        reply.Data.clear();

    u8 cmd = Cmd_PlayerConnect;
    ENetPacket* pkt = enet_packet_create(&cmd, 1, ENET_PACKET_FLAG_RELIABLE);
    enet_host_broadcast(Host, Chan_Cmd, pkt);
}

void LAN::End(int inst)
{
    if (!Host) return;

    ConnectedBitmask &= ~(1 << MyPlayer.ID);

    u8 cmd = Cmd_PlayerDisconnect;
    ENetPacket* pkt = enet_packet_create(&cmd, 1, ENET_PACKET_FLAG_RELIABLE);
    enet_host_broadcast(Host, Chan_Cmd, pkt);
}


int LAN::SendPacketGeneric(u32 type, u8* packet, int len, u64 timestamp)
{
    if (!Host) return 0;

    // TODO make the reliable part optional?
    //u32 flags = ENET_PACKET_FLAG_RELIABLE;
    u32 flags = ENET_PACKET_FLAG_UNSEQUENCED;
    // with a client's early reply the host goes on as if the client had got the command, so it must get it;
    // and in order with the other frames, or the client goes past a command that is sent again
    if (EarlyReplyPeers && (type == 0 || type == 1 || type == 3))
        flags = ENET_PACKET_FLAG_RELIABLE;

    ENetPacket* enetpacket = enet_packet_create(nullptr, sizeof(MPPacketHeader)+len, flags);

    MPPacketHeader pktheader;
    pktheader.Magic = 0x4946494E;
    pktheader.SenderID = MyPlayer.ID;
    pktheader.Type = type;
    pktheader.Length = len;
    pktheader.Timestamp = timestamp;
    memcpy(&enetpacket->data[0], &pktheader, sizeof(MPPacketHeader));
    if (len)
        memcpy(&enetpacket->data[sizeof(MPPacketHeader)], packet, len);

    if (((type & 0xFFFF) == 2 || (type & 0xFFFF) == 4) && LastHostPeer)
        enet_peer_send(LastHostPeer, Chan_MP, enetpacket);
    else
    {
        // each player once, whatever connections there are
        for (ENetPeer* peer : RemotePeers)
        {
            if (peer)
                enet_peer_send(peer, Chan_MP, enetpacket);
        }
    }
    if (enetpacket->referenceCount == 0)
        enet_packet_destroy(enetpacket);
    enet_host_flush(Host);

    return len;
}

int LAN::RecvPacketGeneric(u8* packet, bool block, u64* timestamp)
{
    if (!Host) return 0;

    ProcessLAN(block ? 2 : 1, RecvTimeout);
    if (RXQueue.empty()) return 0;

    ENetPacket* enetpacket = RXQueue.front();
    RXQueue.pop();
    MPPacketHeader* header = (MPPacketHeader*)&enetpacket->data[0];

    u32 len = header->Length;
    // the length comes from the peer: a packet with less data than it says is dropped
    if (len > enetpacket->dataLength - sizeof(MPPacketHeader))
    {
        enet_packet_destroy(enetpacket);
        return 0;
    }
    if (len)
    {
        if (len > 2048) len = 2048;

        memcpy(packet, &enetpacket->data[sizeof(MPPacketHeader)], len);

        if (header->Type == 1)
        {
            LastHostID = header->SenderID;
            LastHostPeer = (ENetPeer*)enetpacket->userData;
        }
    }

    if (timestamp) *timestamp = header->Timestamp;
    enet_packet_destroy(enetpacket);
    return len;
}


int LAN::SendPacket(int inst, u8* packet, int len, u64 timestamp)
{
    return SendPacketGeneric(0, packet, len, timestamp);
}

int LAN::RecvPacket(int inst, u8* packet, u64* timestamp)
{
    return RecvPacketGeneric(packet, false, timestamp);
}


int LAN::SendCmd(int inst, u8* packet, int len, u64 timestamp)
{
    PrevCmdTime = LastCmdTime;
    LastCmdTime = timestamp;
    // what's here already was set before this command, also if the client's clock is a bit ahead
    for (EarlyReply& reply : EarlyReplies)
        reply.Timestamp = std::min(reply.Timestamp, timestamp);
    return SendPacketGeneric(1, packet, len, timestamp);
}

int LAN::SendReply(int inst, u8* packet, int len, u64 timestamp, u16 aid)
{
    return SendPacketGeneric(2 | (aid<<16), packet, len, timestamp);
}

int LAN::SendEarlyReply(int inst, u8* packet, int len, u64 timestamp, u16 aid, u64 lastcmd)
{
    if (!LastHostPeer || !(EarlyReplyPeers & (1 << LastHostID)) || len <= 0 || len > 1024) return 0;

    u8 data[sizeof(u64) + 1024];
    memcpy(data, &lastcmd, sizeof(u64));
    memcpy(&data[sizeof(u64)], packet, len);
    return SendPacketGeneric(4 | (aid<<16), data, sizeof(u64) + len, timestamp);
}

int LAN::SendAck(int inst, u8* packet, int len, u64 timestamp)
{
    return SendPacketGeneric(3, packet, len, timestamp);
}

int LAN::RecvHostPacket(int inst, u8* packet, u64* timestamp)
{
    if (LastHostID != -1)
    {
        // check if the host is still connected

        if (!(ConnectedBitmask & (1<<LastHostID)))
            return -1;
    }

    return RecvPacketGeneric(packet, true, timestamp);
}

u16 LAN::RecvReplies(int inst, u8* packets, u64 timestamp, u16 aidmask)
{
    if (!Host) return 0;

    u16 ret = 0;
    u16 myinstmask = 1 << MyPlayer.ID;

    if ((myinstmask & ConnectedBitmask) == ConnectedBitmask)
        return 0;

    // while the host waits for replies, another DS may ask to join: that's for the next RecvPacket()
    auto keepRequests = [this]
    {
        while (!RXQueue.empty())
        {
            HeldPackets.push_back(RXQueue.front());
            RXQueue.pop();
        }
        for (ENetPacket* packet : HeldPackets)
            RXQueue.push(packet);
        HeldPackets.clear();
    };

    // one limit for the whole call, however many frames come that are no replies
    const u32 start = (u32)Platform::GetMSCount();
    for (;;)
    {
        ret |= TakeEarlyReplies(packets, aidmask & ~ret, myinstmask);
        if (((myinstmask & ConnectedBitmask) == ConnectedBitmask) || ((ret & aidmask) == aidmask))
        {
            keepRequests();
            return ret;
        }

        const int left = RecvTimeout - (int)((u32)Platform::GetMSCount() - start);
        if (left <= 0)
        {
            // no more replies available
            keepRequests();
            return ret;
        }

        ProcessLAN(2, left);
        if (RXQueue.empty()) continue;

        ENetPacket* enetpacket = RXQueue.front();
        RXQueue.pop();
        if (IsConnectRequest(enetpacket))
        {
            if (HeldPackets.size() < kMaxHeldPackets)
                HeldPackets.push_back(enetpacket);
            else
                enet_packet_destroy(enetpacket);
            continue;
        }

        MPPacketHeader* header = (MPPacketHeader*)&enetpacket->data[0];
        bool good = true;
        if ((header->Type & 0xFFFF) != 2)
            good = false;
        else if (header->Timestamp < (timestamp - 32))
            good = false;
        // the length and the client id come from the peer: the data must be there, and aid 1-15 picks a slot of packets
        else if (header->Length > enetpacket->dataLength - sizeof(MPPacketHeader))
            good = false;
        else if (header->Length && ((header->Type >> 16) < 1 || (header->Type >> 16) > 15))
            good = false;

        if (good)
        {
            u32 len = header->Length;
            if (len)
            {
                if (len > 1024) len = 1024;

                u32 aid = header->Type >> 16;
                memcpy(&packets[(aid-1)*1024], &enetpacket->data[sizeof(MPPacketHeader)], len);

                ret |= (1<<aid);
            }

            myinstmask |= (1<<header->SenderID);
            if (((myinstmask & ConnectedBitmask) == ConnectedBitmask) ||
                ((ret & aidmask) == aidmask))
            {
                // all the clients have sent their reply
                enet_packet_destroy(enetpacket);
                keepRequests();
                return ret;
            }
        }

        enet_packet_destroy(enetpacket);
    }
}

}
