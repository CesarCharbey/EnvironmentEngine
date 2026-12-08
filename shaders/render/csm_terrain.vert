#version 460 core
//  shaders/render/csm_terrain.vert                                     [DEV 2]
//  Projection de profondeur d'une cascade CSM pour le terrain (heightNormalTex).
#include "common/global_ubo.glsl"

layout(location = 0) in vec3 aGrid;

layout(binding = TEX_HeightNormal) uniform sampler2D uHeightNormal;

uniform mat4  uLightViewProj;
uniform vec3  uChunkOffset;
uniform float uSkirtDepth;

void main() {
    vec2  uv  = aGrid.xz / CHUNK_SIZE_METERS;
    float h   = textureLod(uHeightNormal, uv, 0.0).r;
    vec3  pos = uChunkOffset + vec3(aGrid.x, h - aGrid.y * uSkirtDepth, aGrid.z);
    gl_Position = uLightViewProj * vec4(pos, 1.0);
}
