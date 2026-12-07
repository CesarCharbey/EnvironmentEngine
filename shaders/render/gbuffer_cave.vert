#version 460 core
//  shaders/render/gbuffer_cave.vert                                    [DEV 2]
//  Maillage 3D de caverne / voûte (Surface Nets Dev 1 -> CaveVertex).
#include "common/global_ubo.glsl"

layout(location = 0) in vec4 aPosSkyVis;  // xyz = position locale au chunk (m), w = skyVisibility [0, 1]
layout(location = 1) in vec4 aNormWet;    // xyz = normale monde (vers l'air), w = wetness [0, 1]

uniform vec3 uChunkOffset;  // coin du chunk relatif à l'origine de rendu (m)

out VS_OUT {
    vec3  worldPos;
    vec3  normal;
    float skyVis;
    float wetness;
    vec4  clipCurr;
    vec4  clipPrev;
} vsOut;

void main() {
    vec3 pos        = uChunkOffset + aPosSkyVis.xyz;
    vsOut.worldPos  = pos;
    vsOut.normal    = aNormWet.xyz;
    vsOut.skyVis    = aPosSkyVis.w;
    vsOut.wetness   = aNormWet.w;
    vsOut.clipCurr  = uEnv.viewProj * vec4(pos, 1.0);
    vsOut.clipPrev  = uEnv.prevViewProj * vec4(pos, 1.0);
    gl_Position     = vsOut.clipCurr;
}
