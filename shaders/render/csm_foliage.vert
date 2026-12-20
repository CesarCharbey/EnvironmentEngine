#version 460 core
//  shaders/render/csm_foliage.vert                                     [DEV 2]
//  Projection de profondeur d'une cascade CSM pour les vrais meshes 3D de végétation
//  (FoliageMeshLibrary) : morphologie par variante et vent hiérarchique identiques
//  à gbuffer_foliage.vert.
#include "common/global_ubo.glsl"

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aColorWind;    // rgb = couleur linéaire, a = windWeight [0..1]
layout(location = 4) in vec2 aFoliageMeta;  // x = leafMask [0 bois/roche, 1 feuillage], y = AO

out vec2 vUv;

layout(std430, binding = SSBO_FoliageInstances) readonly buffer FoliageInstanceBuffer {
    FoliageInstance instances[];
};

uniform mat4  uLightViewProj;
uniform vec3  uChunkOffset;
uniform float uWindStrength;
uniform vec4  uArchetypeHeights;
uniform vec4  uFoliageFade;
uniform uvec4 uArchetypeFromAsset;
uniform int   uSpeciesFilter;  // -1 = tous, 0 = conifère (variant == 0), 1 = feuillu (variant != 0)

vec3 EvaluateWind(vec3 localPos, vec2 stableXZ, vec3 localNormal, int archetype, float scale,
                  float instRand, float windWeight, float leafMask, float t) {
    if (windWeight <= 0.0001 || archetype == FOLIAGE_ROCK || uWindStrength <= 0.0001) return vec3(0.0);

    float speed = envWindSpeed();
    if (speed <= 0.001) return vec3(0.0);

    vec2 windRaw = envWindDirection();
    float dirLen = length(windRaw);
    vec2 windDir = (dirLen > 1e-4) ? (windRaw / dirLen) : vec2(1.0, 0.0);
    vec2 windPerp = vec2(-windDir.y, windDir.x);

    float turb      = clamp(uEnv.windDirSpeed.w, 0.0, 1.5);
    float gustFreq  = max(uEnv.windGust.x, 0.05);
    float gustAmp   = clamp(uEnv.windGust.y, 0.0, 2.0);
    float effWind   = speed * uWindStrength;

    float wavePhase = dot(stableXZ, windDir) * 0.042 - t * (1.15 + speed * 0.28)
                    + sin(dot(stableXZ, windPerp) * 0.031) * 1.4;
    float waveMacro = 0.68 + 0.32 * sin(wavePhase);
    float gustPulse = 1.0 + gustAmp * (0.5 + 0.5 * sin(wavePhase * 0.47 + t * 6.2831853 * gustFreq * 0.35));

    float primaryAmp = 0.055;
    float branchAmp  = 0.015;
    float flutterAmp = 0.025;
    float oscFreq    = 2.6;
    if (archetype == FOLIAGE_SHRUB) {
        primaryAmp = 0.032; branchAmp = 0.018; flutterAmp = 0.028; oscFreq = 2.1;
    } else if (archetype == FOLIAGE_TREE) {
        primaryAmp = 0.016; branchAmp = 0.024; flutterAmp = 0.022; oscFreq = 1.05;
    }

    float instPhase = instRand * 6.2831853 + dot(stableXZ, vec2(0.07, 0.11));

    float trunkOsc  = 0.72 + 0.38 * sin(t * (oscFreq + speed * 0.12) + instPhase);
    float latOsc    = 0.22 * sin(t * (oscFreq * 1.43) + instPhase * 1.7 + 1.1);
    float heightRef = max(uArchetypeHeights[clamp(archetype, 0, 3)] * scale, 0.4);
    float bendMag   = effWind * primaryAmp * heightRef * windWeight * waveMacro * gustPulse * trunkOsc;
    vec2  bendXZ    = windDir * bendMag + windPerp * (effWind * primaryAmp * 0.45 * heightRef * windWeight * latOsc);

    vec2  branchFreqXZ = (archetype == FOLIAGE_TREE) ? vec2(0.45, 0.55) : vec2(1.7, 2.3);
    float branchPhase  = dot(localPos.xz, branchFreqXZ) + instPhase * 1.3;
    float branchWave   = sin(t * (2.3 + turb * 1.6 + speed * 0.16) + branchPhase);
    float branchMag    = effWind * branchAmp * leafMask * windWeight * (0.6 + 0.6 * gustPulse) * branchWave;
    vec3  branchDisp   = vec3(windDir.x * 0.7 + windPerp.x * 0.5, 0.35, windDir.y * 0.7 + windPerp.y * 0.5) * branchMag;

    vec3  leafFreq    = (archetype == FOLIAGE_TREE) ? vec3(1.8, 1.4, 1.7) : vec3(7.1, 5.3, 6.7);
    float leafPhase   = dot(localPos, leafFreq) + instPhase * 2.9;
    float leafWave    = sin(t * (5.8 + turb * 4.2 + speed * 0.30) + leafPhase);
    float leafMag     = effWind * flutterAmp * (0.30 + 0.85 * turb) * leafMask * windWeight * gustPulse * leafWave;
    vec3  flutterDisp = (localNormal * 0.65 + vec3(windPerp.x, 0.35, windPerp.y) * 0.35) * leafMag;

    float arcDrop = -0.45 * dot(bendXZ, bendXZ) / max(localPos.y, 0.35);

    return vec3(bendXZ.x, arcDrop, bendXZ.y) + branchDisp + flutterDisp;
}

void main() {
    FoliageInstance inst = instances[gl_BaseInstance + gl_InstanceID];
    int   archetype = clamp(int(inst.params.y + 0.5), 0, 3);
    int   variant   = int(inst.params.z + 0.5);
    float instRand  = inst.params.w;

    if (archetype == FOLIAGE_TREE && uSpeciesFilter >= 0) {
        bool isConifer = (variant == 0);
        if ((uSpeciesFilter == 0 && !isConifer) || (uSpeciesFilter == 1 && isConifer)) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
    }

    vec3  basePos  = uChunkOffset + inst.positionScale.xyz;
    float distCam  = length(basePos - envCameraPosition());
    float distFade = 1.0 - smoothstep(uFoliageFade.z, uFoliageFade.w, distCam);
    if (archetype == FOLIAGE_GRASS) {
        distFade = 1.0 - smoothstep(uFoliageFade.x, uFoliageFade.y, distCam);
    } else if (archetype == FOLIAGE_SHRUB) {
        distFade = 1.0 - smoothstep(260.0, 340.0, distCam);
    } else if (archetype == FOLIAGE_ROCK) {
        distFade = 1.0 - smoothstep(420.0, 500.0, distCam);
    }
    if (distFade <= 0.002) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    float scale = inst.positionScale.w * distFade;
    vec3  local = aPos;
    vec3  n     = normalize(aNormal);

    if (archetype == FOLIAGE_TREE) {
        if (variant == 0) {
            if (uArchetypeFromAsset[2] == 0u) {
                local.xz *= 0.80;
                local.y  *= 1.10;
            }
        } else if (variant == 1) {
            if (uArchetypeFromAsset[2] == 0u) {
                float canopyMul = mix(1.0, 1.24, smoothstep(2.0, 5.5, local.y));
                local.xz *= canopyMul;
                local.y  *= 0.98;
            }
        } else if (variant == 2) {
            local.xz *= (uArchetypeFromAsset[2] == 0u) ? 1.24 : 1.16;
            local.y  *= 1.16;
        } else {
            local.xz *= (uArchetypeFromAsset[2] == 0u) ? 1.22 : 1.15;
            local.y  *= 0.92;
        }
    } else if (archetype == FOLIAGE_ROCK && uArchetypeFromAsset[3] == 0u) {
        float flatScale = (variant == 1) ? 0.72 : (variant == 2 ? 1.25 : 1.0);
        local.xz *= mix(0.85, 1.18, instRand);
        local.y  *= flatScale;
    }

    local *= scale;

    float cy = cos(inst.params.x);
    float sy = sin(inst.params.x);
    local = vec3(cy * local.x - sy * local.z, local.y, sy * local.x + cy * local.z);
    n     = normalize(vec3(cy * n.x - sy * n.z, n.y, sy * n.x + cy * n.z));

    vec2 stableXZ = mod(basePos.xz + vec2(uEnv.originChunk.xy) * CHUNK_SIZE_METERS, 4096.0);
    vec3 disp     = EvaluateWind(local, stableXZ, n, archetype, scale, instRand,
                                 aColorWind.a, aFoliageMeta.x, envTime());

    vUv         = aUv;
    gl_Position = uLightViewProj * vec4(basePos + local + disp, 1.0);
}
