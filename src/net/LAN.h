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

#ifndef LAN_H
#define LAN_H

#include <functional>
#include <string>
#include <vector>
#include <map>
#include <queue>

#include <enet/enet.h>

#ifndef socket_t
    #ifdef __WIN32__
        #include <winsock2.h>
        #define socket_t    SOCKET
    #else
        #define socket_t    int
    #endif
#endif

#include "types.h"
#include "Platform.h"
#include "MPInterface.h"

namespace melonDS
{

class LAN : public MPInterface
{
public:
    LAN() noexcept;
    LAN(const LAN&) = delete;
    LAN& operator=(const LAN&) = delete;
    LAN(LAN&& other) = delete;
    LAN& operator=(LAN&& other) = delete;
    ~LAN() noexcept;

    enum PlayerStatus
    {
        Player_None = 0,        // no player in this entry
        Player_Client,          // game client
        Player_Host,            // game host
        Player_Connecting,      // player still connecting
        Player_Disconnected,    // player disconnected
    };

    struct Player
    {
        int ID;
        char Name[32];
        PlayerStatus Status;
        u32 Address;

        bool IsLocalPlayer;
        u32 Ping;
    };

    struct DiscoveryData
    {
        u32 Magic;
        u32 Version;
        u32 Tick;
        char SessionName[64];
        u8 NumPlayers;
        u8 MaxPlayers;
        u8 Status; // 0=idle 1=playing
    };

    bool StartDiscovery();
    void EndDiscovery();
    bool StartHost(const char* player, int numplayers);
    // Blocks for up to 5 s, or until [isCancelled] says so
    bool StartClient(const char* player, const char* host, const std::function<bool()>& isCancelled = {});
    void EndSession();

    std::map<u32, DiscoveryData> GetDiscoveryList();
    std::vector<Player> GetPlayerList();
    int GetNumPlayers() { return NumPlayers; }
    int GetMaxPlayers() { return MaxPlayers; }

    void Process() override;
    // In place of Process() while no frames run: answers the other players and throws the MP frames away.
    // A paused DS that goes on later still gets the host's first command, which the host can have an early reply for
    void ProcessIdle(bool ispaused);

    void Begin(int inst) override;
    void End(int inst) override;

    int SendPacket(int inst, u8* data, int len, u64 timestamp) override;
    int RecvPacket(int inst, u8* data, u64* timestamp) override;
    int SendCmd(int inst, u8* data, int len, u64 timestamp) override;
    int SendReply(int inst, u8* data, int len, u64 timestamp, u16 aid) override;
    int SendEarlyReply(int inst, u8* data, int len, u64 timestamp, u16 aid, u64 lastcmd) override;
    int SendAck(int inst, u8* data, int len, u64 timestamp) override;
    int RecvHostPacket(int inst, u8* data, u64* timestamp) override;
    u16 RecvReplies(int inst, u8* data, u64 timestamp, u16 aidmask) override;

private:
    bool Inited;
    bool Active;
    bool IsHost;

    ENetHost* Host;
    ENetPeer* RemotePeers[16];

    socket_t DiscoverySocket;
    u32 DiscoveryLastTick;
    std::map<u32, DiscoveryData> DiscoveryList;
    Platform::Mutex* DiscoveryMutex;

    Player Players[16];
    int NumPlayers;
    int MaxPlayers;
    Platform::Mutex* PlayersMutex;

    Player MyPlayer;
    u32 HostAddress;

    u16 ConnectedBitmask;

    int LastHostID;
    ENetPeer* LastHostPeer;
    std::queue<ENetPacket*> RXQueue;
    // Only within RecvReplies(), which puts them back into RXQueue
    std::vector<ENetPacket*> HeldPackets;

    // A client's reply to the command after LastCmd, which came before that command was sent
    struct EarlyReply
    {
        u64 LastCmd = 0;
        u64 Timestamp = 0;
        int SenderID = 0;
        std::vector<u8> Data; // empty if there is none
    };
    EarlyReply EarlyReplies[16]; // by client ID (AID)
    bool SkipHostFrames; // paused, and past the host's first command
    u16 EarlyReplyPeers; // the players whose app knows early replies
    u64 LastCmdTime, PrevCmdTime; // timestamps of this DS's last two commands

    u32 FrameCount;

    void ProcessDiscovery();
    void UpdatePings();
    // Tells every connected player goodbye, and waits a moment for the answers
    void DisconnectPeers();
    // Whether the MP frame has a whole header, with the ID of the player it comes from
    bool IsMPFrameGood(const ENetEvent& event) const;
    // Tells [peer] that this player's DS has its wifi on, which it did before [peer] joined
    void SendConnectedState(ENetPeer* peer);
    // Tells a new [peer] that this app knows early replies; one that doesn't ignores it
    void SendEarlyReplySupport(ENetPeer* peer);
    // While paused: whether to keep [packet] for later. [numcmds] counts the commands in this pass
    bool KeepWhilePaused(ENetPacket* packet, int& numcmds);
    void KeepEarlyReply(const ENetPacket* packet);
    // Copies the early replies to the last command that are there, and returns their client IDs
    u16 TakeEarlyReplies(u8* packets, u16 aidmask, u16& sendermask);
    // The host's first message to a client; false if it isn't one
    bool ReadClientInit(const ENetEvent& event);
    // Three or more players: a DS that isn't the session's host can host the game, so every client needs the others
    void ConnectToClients();
    bool IsOnHostDevice(const Player& player) const;
    // Whether a connection to [player] is there or being made
    bool HasLinkTo(const Player& player) const;
    // [data] is the wire's Players array; the caller holds PlayersMutex
    void ReadPlayerList(const u8* data);

    void HostUpdatePlayerList();
    void ClientUpdatePlayerList();

    void ProcessHostEvent(ENetEvent& event);
    void ProcessClientEvent(ENetEvent& event);
    void ProcessEvent(ENetEvent& event);
    // [timeout] is type 2's, in milliseconds
    void ProcessLAN(int type, int timeout = 0);

    int SendPacketGeneric(u32 type, u8* packet, int len, u64 timestamp);
    int RecvPacketGeneric(u8* packet, bool block, u64* timestamp);
};

}

#endif // LAN_H
