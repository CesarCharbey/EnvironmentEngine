#version 460 core
//  shaders/render/gbuffer_horizon.vert                                 [DEV 2]
//  Clipmap macro-terrain d'horizon (32.768 km) centré autour de la caméra.
//  Abaisse doucement les sommets à l'intérieur de la couronne de chunks réels
//  pour éviter tout Z-fighting avec la géométrie détaillée.
#include "common/global_ubo.glsl"

layout(location = 0) in vec3 aGrid;  // aGrid.xz dans [0, 1]^2 (distribution radiale)

layout(binding = TEX_HydroMacro) uniform sampler2D uHorizonMacro;

uniform vec2  uHorizonOriginRel;          // coin min XZ relatif à l'origine de rendu (m)
uniform float uHorizonExtent;             // 32768.0 m
uniform float uHorizonSectorRadius[16];   // rayon max des chunks prêts dans chaque secteur angulaire (m)

out VS_OUT {
    vec3 worldPos;
    vec2 uv;
    vec4 clipCurr;
    vec4 clipPrev;
} vsOut;

void main() {
    vec2  uv         = clamp(aGrid.xz, vec2(0.0), vec2(1.0));
    vec2  halfTexel  = 0.5 / vec2(max(textureSize(uHorizonMacro, 0), ivec2(1)));
    vec2  uvClamped  = clamp(uv, halfTexel, vec2(1.0) - halfTexel);
    vec4  hm         = textureLod(uHorizonMacro, uvClamped, 0.0);
    vec2  worldRelXZ = uHorizonOriginRel + uv * uHorizonExtent;
    vec2  relXZ      = worldRelXZ - envCameraPosition().xz;
    float distCamXZ  = length(relXZ);

    // Interpolation angulaire sur 16 secteurs : évite la tranchée devant la caméra causée par
    // les chunks arrières conservés jusqu'à unloadRadiusChunks_.
    float ang    = atan(relXZ.y, relXZ.x);  // [-pi, pi]
    float sPos   = ((ang + 3.14159265) / 6.28318530) * 16.0 - 0.5;
    int   s0     = int(floor(sPos)) & 15;
    int   s1     = (s0 + 1) & 15;
    float sf     = fract(sPos);
    float readyR = mix(uHorizonSectorRadius[s0], uHorizonSectorRadius[s1], sf);

    float sink = 0.0;
    if (readyR >= 256.0) {
        float deepSink = (1.0 - smoothstep(max(readyR - 448.0, 0.0), max(readyR - 128.0, 64.0), distCamXZ)) * 1600.0;
        float seamBias = (1.0 - smoothstep(max(readyR - 64.0, 0.0), readyR + 256.0, distCamXZ)) * 6.0;
        sink = max(deepSink, seamBias);
    }
    vec3 pos = vec3(worldRelXZ.x, hm.r - sink, worldRelXZ.y);

    vsOut.worldPos = pos;
    vsOut.uv       = uvClamped;
    vsOut.clipCurr = uEnv.viewProj * vec4(pos, 1.0);
    vsOut.clipPrev = uEnv.prevViewProj * vec4(pos, 1.0);
    gl_Position    = vsOut.clipCurr;
}
