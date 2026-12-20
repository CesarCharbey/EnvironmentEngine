#version 460 core
// =============================================================================
//  shaders/render/gbuffer_grass_ring.vert                             [DEV 2]
//  Herbe dynamique centrée caméra (meshes 3D purs, zéro discard).
//    * Position déjà relative à l'origine de rendu (écrite par grass_ring.comp)
//    * Fondu d'échelle doux sur [maxD - 14 m, maxD] sans pop
//    * Vent coupé > 85 m, vélocité temporelle coupée > 40 m
// =============================================================================
#include "common/global_ubo.glsl"

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aColorWind;    // rgb = nuance brin, a = windWeight [0..1]
layout(location = 4) in vec2 aFoliageMeta;  // x = leafMask (1), y = AO

layout(std430, binding = SSBO_FoliageInstances) readonly buffer GrassRingInstanceBuffer {
    FoliageInstance instances[];
};

uniform float uWindStrength;
uniform uint  uBucketBase[5];
uniform uint  uBucketCap[5];
uniform vec4  uGrassFadeParams;  // x=lod1InStart, y=lod1InEnd, z=lod0FadeSpan, w=lod1FadeSpan

out VS_OUT {
    vec3       normal;
    float      h01;
    float      bladeU;
    float      partType;
    float      bladeTone;
    float      ao;
    float      worldY;
    vec2       worldXZ;
    float      distCam;
    float      fadeFactor;
    vec4       clipCurr;
    vec4       clipPrev;
    flat int   variant;
    flat int   biome;
    flat float variation;
    flat float lush;
    flat vec3  macroMul;
} vsOut;

float GrHash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float GrValueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(GrHash21(i), GrHash21(i + vec2(1.0, 0.0)), u.x),
               mix(GrHash21(i + vec2(0.0, 1.0)), GrHash21(i + vec2(1.0, 1.0)), u.x), u.y);
}

float FoliageLushFactor(vec2 absXZ) {
    float n0 = GrValueNoise(absXZ * 0.00055 + vec2(13.7, -41.2));
    float n1 = GrValueNoise(absXZ * 0.00145 + vec2(-29.1, 7.4));
    return smoothstep(0.26, 0.66, n0 * 0.70 + n1 * 0.30);
}

vec3 EvaluateGrassWind(vec3 localPos, vec2 stableXZ, float scale, float instRand, float windWeight, float t) {
    if (windWeight <= 0.0001 || uWindStrength <= 0.0001) return vec3(0.0);
    float speed = envWindSpeed();
    if (speed <= 0.001) return vec3(0.0);

    vec2  windRaw  = envWindDirection();
    float dirLen   = length(windRaw);
    vec2  windDir  = (dirLen > 1e-4) ? (windRaw / dirLen) : vec2(1.0, 0.0);
    vec2  windPerp = vec2(-windDir.y, windDir.x);

    float turb      = clamp(uEnv.windDirSpeed.w, 0.0, 1.5);
    float gustFreq  = max(uEnv.windGust.x, 0.05);
    float gustAmp   = clamp(uEnv.windGust.y, 0.0, 2.0);
    float effWind   = speed * uWindStrength;

    float wavePhase = dot(stableXZ, windDir) * 0.048 - t * (1.25 + speed * 0.30)
                    + sin(dot(stableXZ, windPerp) * 0.036) * 1.3;
    float waveMacro = 0.62 + 0.38 * sin(wavePhase);
    float gustPulse = 1.0 + gustAmp * (0.5 + 0.5 * sin(wavePhase * 0.50 + t * 6.2831853 * gustFreq * 0.38));

    float instPhase = instRand * 6.2831853 + dot(stableXZ, vec2(0.11, 0.17));
    float osc       = 0.72 + 0.38 * sin(t * (2.6 + speed * 0.14 + turb * 0.8) + instPhase);
    float latOsc    = 0.20 * sin(t * 3.7 + instPhase * 1.5 + 0.9);

    float hRef      = max(0.65 * scale, 0.35);
    float bendMag   = effWind * 0.068 * hRef * windWeight * waveMacro * gustPulse * osc;
    vec2  bendXZ    = windDir * bendMag + windPerp * (effWind * 0.028 * hRef * windWeight * latOsc);
    float arcDrop   = -0.45 * dot(bendXZ, bendXZ) / max(localPos.y, 0.25);

    return vec3(bendXZ.x, arcDrop, bendXZ.y);
}

void main() {
    uint bucketCap = uBucketCap[4];
    for (int b = 0; b < 5; ++b) {
        if (uint(gl_BaseInstance) == uBucketBase[b]) {
            bucketCap = uBucketCap[b];
            break;
        }
    }
    if (uint(gl_InstanceID) >= bucketCap) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    FoliageInstance inst = instances[gl_BaseInstance + gl_InstanceID];
    vec3  basePos  = inst.positionScale.xyz;
    float maxD     = inst.params.y;
    int   packedBV = int(inst.params.z + 0.5);
    int   biome    = packedBV / 4;
    int   variant  = packedBV & 3;
    float instRand = inst.params.w;

    bool  isLod1   = (uint(gl_BaseInstance) >= uBucketBase[4]);
    float distCam  = length(basePos - envCameraPosition());
    float fadeSpan = isLod1 ? uGrassFadeParams.w : uGrassFadeParams.z;
    float fadeOut  = 1.0 - smoothstep(maxD - fadeSpan, maxD, distCam);
    float fadeIn   = isLod1 ? smoothstep(uGrassFadeParams.x, uGrassFadeParams.y, distCam) : 1.0;
    float distFade = fadeOut * fadeIn;
    if (distFade <= 0.002) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    float scale         = inst.positionScale.w;
    float widen         = 1.0 + smoothstep(26.0, 130.0, distCam) * (isLod1 ? 1.35 : 0.35);
    float heightFlatten = mix(1.0, 0.72, smoothstep(45.0, 165.0, distCam));
    float scaleXZ       = scale * mix(0.55, 1.0, distFade) * widen;
    float scaleY        = scale * mix(0.20, 1.0, distFade) * heightFlatten;
    float ySink         = -(1.0 - distFade) * 0.14 * scale;
    // Ne pas élargir les pétales/épis à distance au-delà du scale normal
    float partType      = aFoliageMeta.x;
    float bladeWiden    = (partType >= 1.5) ? (scale * mix(0.55, 1.0, distFade)) : scaleXZ;
    vec3  local         = vec3(aPos.x * bladeWiden, aPos.y * scaleY + ySink, aPos.z * bladeWiden);
    vec3  n             = normalize(aNormal);

    float cy = cos(inst.params.x);
    float sy = sin(inst.params.x);
    local = vec3(cy * local.x - sy * local.z, local.y, sy * local.x + cy * local.z);
    n     = normalize(vec3(cy * n.x - sy * n.z, n.y, sy * n.x + cy * n.z));

    vec2  stableXZ   = mod(basePos.xz + vec2(uEnv.originChunk.xy & 63) * CHUNK_SIZE_METERS, 4096.0);
    float windWeight = aColorWind.a;

    vec3 dispCurr = vec3(0.0);
    vec3 dispPrev = vec3(0.0);
    if (distCam < 85.0) {
        float tCurr = envTime();
        dispCurr    = EvaluateGrassWind(local, stableXZ, scale * distFade, instRand, windWeight, tCurr);
        if (distCam < 40.0) {
            float tPrev = tCurr - clamp(envDeltaTime(), 0.0, 0.1);
            dispPrev    = EvaluateGrassWind(local, stableXZ, scale * distFade, instRand, windWeight, tPrev);
        } else {
            dispPrev = dispCurr;
        }
    }

    vec3 posCurr = basePos + local + dispCurr;
    vec3 posPrev = basePos + local + dispPrev;

    // Légère inclinaison de la normale avec le vent pour faire rouler la lumière sur les vagues de prairie
    vec3 windTilt = vec3(dispCurr.x * 0.45, 0.0, dispCurr.z * 0.45);
    vsOut.normal     = normalize(n + windTilt);
    vsOut.h01        = clamp(aUv.y, 0.0, 1.0);
    vsOut.bladeU     = clamp(aUv.x, 0.0, 1.0);
    vsOut.partType   = partType;
    vsOut.bladeTone  = aColorWind.r;
    vsOut.ao         = aFoliageMeta.y;
    vsOut.worldY     = posCurr.y;
    vsOut.worldXZ    = posCurr.xz;
    vsOut.distCam    = distCam;
    vsOut.fadeFactor = distFade;
    vsOut.variant    = variant;
    vsOut.biome      = biome;
    vsOut.variation  = instRand;
    vec2  absXZ      = basePos.xz + vec2(uEnv.originChunk.xy & 63) * CHUNK_SIZE_METERS;
    float lush       = FoliageLushFactor(absXZ);
    float macroBig   = GrValueNoise(absXZ * 0.0045 + vec2(5.1, -11.7));
    float macroMid   = GrValueNoise(absXZ * 0.015  + vec2(-17.3, 23.9));
    vec3  macroTint  = mix(vec3(0.84, 0.88, 0.86), vec3(1.14, 1.10, 0.96), macroBig * 0.62 + macroMid * 0.38);
    vsOut.lush       = lush;
    vsOut.macroMul   = mix(vec3(1.0), macroTint, 0.85);
    vsOut.clipCurr   = uEnv.viewProj * vec4(posCurr, 1.0);
    vsOut.clipPrev   = uEnv.prevViewProj * vec4(posPrev, 1.0);
    gl_Position      = vsOut.clipCurr;
}
