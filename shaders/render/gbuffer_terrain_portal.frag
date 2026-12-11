#version 460 core
//  shaders/render/gbuffer_terrain_portal.frag                          [DEV 2]
//  Variante avec découpe des portails de cavernes (chunks ayant CaveMesh actif).
#define ENV_TERRAIN_CAVE_PORTAL 1
#include "render/gbuffer_terrain_common.glsl"
