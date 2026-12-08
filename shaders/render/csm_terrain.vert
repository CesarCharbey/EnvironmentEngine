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
    vec2  uv          = aGrid.xz / CHUNK_SIZE_METERS;
    vec2  texSize     = vec2(textureSize(uHeightNormal, 0));
    vec2  halfTexel   = 0.5 / max(texSize, vec2(1.0));
    vec2  uvClamped   = clamp(uv, halfTexel, 1.0 - halfTexel);
    vec4  hn          = textureLod(uHeightNormal, uvClamped, 0.0);
    vec2  deltaMeters = (uv - uvClamped) * CHUNK_SIZE_METERS;
    vec2  grad        = hn.b > 0.05 ? clamp(-vec2(hn.g, hn.a) / max(hn.b, 0.25), vec2(-4.0), vec2(4.0)) : vec2(0.0);
    float h           = hn.r + dot(grad, deltaMeters);
    vec3  pos         = uChunkOffset + vec3(aGrid.x, h - aGrid.y * uSkirtDepth, aGrid.z);
    gl_Position = uLightViewProj * vec4(pos, 1.0);
}
