#version 460 core
//  shaders/render/cave_water.vert                                      [DEV 2]
//  Ruban d'eau 3D souterrain à l'intérieur des tunnels Surface Nets (CaveVertex).
//    * aPosSkyVis.xyz = position locale au chunk (m), .w = skyVis [0, 1]
//    * aFlowPortal.xz = direction d'écoulement (normalisée), .y = facteur vitesse, .w = portal [0, 1]
#include "common/global_ubo.glsl"

layout(location = 0) in vec4 aPosSkyVis;
layout(location = 1) in vec4 aFlowPortal;

uniform vec3 uChunkOffset;

out VS_OUT {
    vec3  worldPos;
    vec2  x0;
    vec2  flow;
    float skyVis;
    float portal;
} vsOut;

void main() {
    vec3 P = uChunkOffset + aPosSkyVis.xyz;
    vsOut.worldPos = P;
    vsOut.x0       = P.xz;
    vsOut.flow     = aFlowPortal.xz * aFlowPortal.y;
    vsOut.skyVis   = aPosSkyVis.w;
    vsOut.portal   = aFlowPortal.w;
    gl_Position    = uEnv.viewProj * vec4(P, 1.0);
}
