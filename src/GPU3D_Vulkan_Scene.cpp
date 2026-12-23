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

// The polygons' vertices, indices and render keys, and the frame's constants

#include "GPU3D_Vulkan_Scene.h"

namespace melonDS
{

void BuildVkScene(const VkSceneInput& input, VkScene& scene)
{
    scene.HasPolygons = scene.ClearBitmap = scene.EdgeMark = scene.EdgePass = scene.FogPass = false;
    scene.FirstTranslucent = -1;
    scene.NumPolygons = scene.NumVertices = scene.NumEdges = scene.NumIndices = scene.NumSkirtIndices = 0;
}

}
