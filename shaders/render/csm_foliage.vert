#version 460 core
//  shaders/render/csm_foliage.vert                                     [DEV 2]
//  Projection de profondeur d'une cascade CSM pour la végétation instanciée :
//  géométrie et balancement au vent identiques à gbuffer_foliage.vert.
#include "common/global_ubo.glsl"

layout(std430, binding = SSBO_FoliageInstances) readonly buffer FoliageInstanceBuffer {
    FoliageInstance instances[];
};

uniform mat4  uLightViewProj;
uniform vec3  uChunkOffset;
uniform float uWindStrength;
uniform int   uSkipGrass;

const vec3 kN[6] = vec3[6](vec3( 1, 0, 0), vec3(-1, 0, 0), vec3(0, 1, 0), vec3(0, -1, 0), vec3(0, 0, 1), vec3(0, 0, -1));
const vec3 kU[6] = vec3[6](vec3( 0, 0,-1), vec3( 0, 0, 1), vec3(1, 0, 0), vec3(1,  0, 0), vec3(1, 0, 0), vec3(-1, 0, 0));
const vec3 kV[6] = vec3[6](vec3( 0, 1, 0), vec3( 0, 1, 0), vec3(0, 0,-1), vec3(0,  0, 1), vec3(0, 1, 0), vec3( 0, 1, 0));
const int  kCorner[6]   = int[6](0, 1, 2, 0, 2, 3);
const vec2 kCornerUV[4] = vec2[4](vec2(-1, -1), vec2(1, -1), vec2(1, 1), vec2(-1, 1));

void main() {
    FoliageInstance inst = instances[gl_BaseInstance + gl_InstanceID];
    int   archetype = int(inst.params.y + 0.5);
    if (uSkipGrass != 0 && archetype == FOLIAGE_GRASS) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    float scale = inst.positionScale.w;

    int  vid  = gl_VertexID % 36;
    int  face = vid / 6;
    vec2 cs   = kCornerUV[kCorner[vid % 6]];
    vec3 p    = 0.5 * kN[face] + 0.5 * (kU[face] * cs.x + kV[face] * cs.y);

    vec3  extent    = vec3(0.35, 0.6, 0.35);
    float taper     = 0.15;
    float stiffness = 0.08;
    if (archetype == FOLIAGE_SHRUB) { extent = vec3(1.4, 1.2, 1.4); taper = 0.55; stiffness = 0.03;  }
    if (archetype == FOLIAGE_TREE)  { extent = vec3(2.2, 7.0, 2.2); taper = 0.10; stiffness = 0.012; }
    if (archetype == FOLIAGE_ROCK)  { extent = vec3(2.2, 0.9, 1.6); taper = 0.70; stiffness = 0.0;   }

    float h01 = p.y + 0.5;
    p.xz *= mix(1.0, taper, h01);

    vec3 local = p * extent * scale;
    local.y += 0.5 * extent.y * scale;

    float c = cos(inst.params.x), s = sin(inst.params.x);
    local = vec3(c * local.x - s * local.z, local.y, s * local.x + c * local.z);

    vec3 basePos = uChunkOffset + inst.positionScale.xyz;
    vec3 pos     = basePos + local;

    float phase = inst.params.w * 6.2831853 + dot(basePos.xz, vec2(0.05, 0.07));
    float gust  = 1.0 + uEnv.windGust.y * sin(envTime() * 6.2831853 * uEnv.windGust.x + phase * 0.5);
    float sway  = 0.65 + 0.35 * sin(envTime() * (1.3 + uEnv.windDirSpeed.w * 2.0) + phase);
    float bend  = envWindSpeed() * stiffness * uWindStrength * extent.y * scale * h01 * h01 * sway * gust;
    pos.xz += envWindDirection() * bend;

    gl_Position = uLightViewProj * vec4(pos, 1.0);
}
