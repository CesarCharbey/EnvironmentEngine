#version 460 core
// =============================================================================
//  shaders/render/gbuffer_foliage.vert                                [DEV 2]
//  Végétation 3D instanciée (meshes procéduraux ou assets .obj) avec animation
//  hiérarchique du vent :
//    1. Vagues de rafales voyageant sur la carte (windDirSpeed + windGust)
//    2. Flexion cohérente des troncs / tiges (conservation approchée de longueur)
//    3. Balancement des branches et bruissement haute fréquence des feuilles
//    4. Vecteurs de mouvement exacts (t vs t - dt) pour la passe TAA / motion.
// =============================================================================
#include "common/global_ubo.glsl"

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aColorWind;    // rgb = couleur lineaire, a = windWeight [0..1]
layout(location = 4) in vec2 aFoliageMeta;  // x = leafMask [0 bois/roche, 1 feuillage], y = AO

layout(std430, binding = SSBO_FoliageInstances) readonly buffer FoliageInstanceBuffer {
    FoliageInstance instances[];
};

uniform vec3  uChunkOffset;          // coin du chunk relatif à l'origine de rendu (m)
uniform float uWindStrength;         // multiplicateur global du vent
uniform vec4  uArchetypeHeights;     // hauteurs de référence des 4 meshes
uniform vec4  uFoliageFade;          // x=grassStart, y=grassEnd, z=farStart, w=farEnd
uniform uvec4 uArchetypeFromAsset;   // 1 si .obj custom chargé, 0 sinon
uniform int   uIsImpostor;           // 1 = imposteur hémi-octaédrique LOD2 (enveloppe convexe 8 sommets)
uniform int   uImpostorGridSize;
uniform vec4  uImpostorBounds[4];    // x=halfW, y=halfH, z=centerY, w=0
uniform vec2  uImpostorHulls[32];    // 4 variantes × 8 sommets normalisés [0, 1]^2
uniform uint  uBucketCap;            // garde anti-débordement si > 0

out VS_OUT {
    vec3       normal;
    vec2       uv;
    vec3       vertexColor;
    float      ao;
    float      leafMask;
    float      worldY;
    vec2       worldXZ;
    float      distCam;
    vec4       clipCurr;
    vec4       clipPrev;
    flat int   archetype;
    flat int   variant;
    flat float variation;
    flat vec2  impCell0;
    flat vec2  impCell1;
    flat vec2  impCell2;
    flat vec3  impWeights;
    flat float impYaw;
    flat float impDistCam;
} vsOut;

vec2 HemiOctEncode(vec3 d) {
    d.y = max(d.y, 0.0);
    float len = length(d);
    d = (len > 1e-6) ? (d / len) : vec3(0.0, 1.0, 0.0);
    vec3 p = d / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
    return vec2(p.x + p.z, p.x - p.z) * 0.5 + 0.5;
}

vec2 EvaluateTreePrimaryWindXZ(vec2 stableXZ, float heightRef, float windWeight, float instRand, float t) {
    if (windWeight <= 0.0001 || uWindStrength <= 0.0001) return vec2(0.0);
    float speed = envWindSpeed();
    if (speed <= 0.001) return vec2(0.0);

    vec2  windRaw  = envWindDirection();
    float dirLen   = length(windRaw);
    vec2  windDir  = (dirLen > 1e-4) ? (windRaw / dirLen) : vec2(1.0, 0.0);
    vec2  windPerp = vec2(-windDir.y, windDir.x);

    float gustFreq  = max(uEnv.windGust.x, 0.05);
    float gustAmp   = clamp(uEnv.windGust.y, 0.0, 2.0);
    float effWind   = speed * uWindStrength;

    float wavePhase = dot(stableXZ, windDir) * 0.042 - t * (1.15 + speed * 0.28)
                    + sin(dot(stableXZ, windPerp) * 0.031) * 1.4;
    float waveMacro = 0.68 + 0.32 * sin(wavePhase);
    float gustPulse = 1.0 + gustAmp * (0.5 + 0.5 * sin(wavePhase * 0.47 + t * 6.2831853 * gustFreq * 0.35));

    const float primaryAmp = 0.016;
    const float oscFreq    = 1.05;
    float instPhase = instRand * 6.2831853 + dot(stableXZ, vec2(0.07, 0.11));
    float trunkOsc  = 0.72 + 0.38 * sin(t * (oscFreq + speed * 0.12) + instPhase);
    float latOsc    = 0.22 * sin(t * (oscFreq * 1.43) + instPhase * 1.7 + 1.1);
    float bendMag   = effWind * primaryAmp * heightRef * windWeight * waveMacro * gustPulse * trunkOsc;
    return windDir * bendMag + windPerp * (effWind * primaryAmp * 0.45 * heightRef * windWeight * latOsc);
}

void EvaluateWind(vec3 localPos, vec2 stableXZ, vec3 localNormal, int archetype, float scale,
                  float instRand, float windWeight, float leafMask, float t,
                  out vec3 outDisp, out vec3 outNormalTilt) {
    outDisp       = vec3(0.0);
    outNormalTilt = vec3(0.0);
    if (windWeight <= 0.0001 || archetype == FOLIAGE_ROCK || uWindStrength <= 0.0001) return;

    float speed = envWindSpeed();
    if (speed <= 0.001) return;

    vec2 windRaw = envWindDirection();
    float dirLen = length(windRaw);
    vec2 windDir = (dirLen > 1e-4) ? (windRaw / dirLen) : vec2(1.0, 0.0);
    vec2 windPerp = vec2(-windDir.y, windDir.x);

    float turb      = clamp(uEnv.windDirSpeed.w, 0.0, 1.5);
    float gustFreq  = max(uEnv.windGust.x, 0.05);
    float gustAmp   = clamp(uEnv.windGust.y, 0.0, 2.0);
    float effWind   = speed * uWindStrength;

    // 1. Vague de rafale se déplaçant dans la direction du vent sur tout le paysage
    float wavePhase = dot(stableXZ, windDir) * 0.042 - t * (1.15 + speed * 0.28)
                    + sin(dot(stableXZ, windPerp) * 0.031) * 1.4;
    float waveMacro = 0.68 + 0.32 * sin(wavePhase);
    float gustPulse = 1.0 + gustAmp * (0.5 + 0.5 * sin(wavePhase * 0.47 + t * 6.2831853 * gustFreq * 0.35));

    // Rigidité par archétype
    float primaryAmp  = 0.055;  // herbe : très souple
    float branchAmp   = 0.015;
    float flutterAmp  = 0.025;
    float oscFreq     = 2.6;
    if (archetype == FOLIAGE_SHRUB) {
        primaryAmp = 0.032; branchAmp = 0.018; flutterAmp = 0.028; oscFreq = 2.1;
    } else if (archetype == FOLIAGE_TREE) {
        primaryAmp = 0.016; branchAmp = 0.024; flutterAmp = 0.022; oscFreq = 1.05;
    }

    float instPhase = instRand * 6.2831853 + dot(stableXZ, vec2(0.07, 0.11));

    // 2. Flexion principale (tronc / tige) : poussée dans le sens du vent + balancement latéral
    float trunkOsc  = 0.72 + 0.38 * sin(t * (oscFreq + speed * 0.12) + instPhase);
    float latOsc    = 0.22 * sin(t * (oscFreq * 1.43) + instPhase * 1.7 + 1.1);
    float heightRef = max(uArchetypeHeights[clamp(archetype, 0, 3)] * scale, 0.4);
    float bendMag   = effWind * primaryAmp * heightRef * windWeight * waveMacro * gustPulse * trunkOsc;
    vec2  bendXZ    = windDir * bendMag + windPerp * (effWind * primaryAmp * 0.45 * heightRef * windWeight * latOsc);

    // 3. Balancement des branches (ancré au tronc : zéro déplacement indépendant près de r = 0)
    float radialW      = (archetype == FOLIAGE_TREE) ? smoothstep(0.18, 1.65, length(localPos.xz)) : 1.0;
    vec2  branchFreqXZ = (archetype == FOLIAGE_TREE) ? vec2(0.45, 0.55) : vec2(1.7, 2.3);
    float branchPhase  = dot(localPos.xz, branchFreqXZ) + instPhase * 1.3;
    float branchWave   = sin(t * (2.3 + turb * 1.6 + speed * 0.16) + branchPhase);
    float branchMag    = effWind * branchAmp * leafMask * radialW * windWeight * (0.6 + 0.6 * gustPulse) * branchWave;
    vec3  branchDisp   = vec3(windDir.x * 0.7 + windPerp.x * 0.5, 0.35, windDir.y * 0.7 + windPerp.y * 0.5) * branchMag;

    // 4. Bruissement haute fréquence des pointes / feuilles
    vec3  leafFreq    = (archetype == FOLIAGE_TREE) ? vec3(1.8, 1.4, 1.7) : vec3(7.1, 5.3, 6.7);
    float leafPhase   = dot(localPos, leafFreq) + instPhase * 2.9;
    float leafWave    = sin(t * (5.8 + turb * 4.2 + speed * 0.30) + leafPhase);
    float leafMag     = effWind * flutterAmp * (0.30 + 0.85 * turb) * leafMask * radialW * windWeight * gustPulse * leafWave;
    vec3  flutterDisp = (localNormal * 0.65 + vec3(windPerp.x, 0.35, windPerp.y) * 0.35) * leafMag;

    // Abaissement vertical pour conserver approximativement la longueur de la tige / du tronc
    float arcDrop = -0.45 * dot(bendXZ, bendXZ) / max(localPos.y, 0.35);

    outDisp = vec3(bendXZ.x, arcDrop, bendXZ.y) + branchDisp + flutterDisp;
    outNormalTilt = vec3(windDir.x, 0.0, windDir.y) * (clamp(bendMag / heightRef, 0.0, 0.45) * 0.45)
                  + vec3(windPerp.x, 0.15, windPerp.y) * (leafMag * 0.4);
}

void main() {
    if (uBucketCap > 0u && uint(gl_InstanceID) >= uBucketCap) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    FoliageInstance inst = instances[gl_BaseInstance + gl_InstanceID];
    int   archetype = clamp(int(inst.params.y + 0.5), 0, 3);
    int   variant   = int(inst.params.z + 0.5);
    float instRand  = inst.params.w;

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

    // Imposteur hémi-octaédrique LOD2 (coque convexe serrée 8 sommets, 6 tris/arbre)
    if (uIsImpostor != 0) {
        int  vIdx       = clamp(variant, 0, 3);
        int  k          = clamp(int(aPos.z + 0.5), 0, 7);
        vec4 b          = uImpostorBounds[vIdx];
        vec2 hullUv     = uImpostorHulls[vIdx * 8 + k];
        vec3 treeCenter = basePos + vec3(0.0, b.z * scale, 0.0);
        vec3 toCamWS    = envCameraPosition() - treeCenter;
        float tcLen     = length(toCamWS);
        toCamWS         = (tcLen > 1e-4) ? (toCamWS / tcLen) : vec3(0.0, 0.0, 1.0);

        // Repère billboard aligné sur camera_basis() de scripts/bake_tree_impostors.py (continu au zénith)
        vec3  billFwd   = normalize(vec3(toCamWS.x, max(toCamWS.y, 0.0), toCamWS.z));
        float hLen      = length(billFwd.xz);
        vec3  billRight = (hLen > 1e-4) ? vec3(billFwd.z / hLen, 0.0, -billFwd.x / hLen) : vec3(1.0, 0.0, 0.0);
        vec3  billUp    = cross(billFwd, billRight);

        // Direction caméra en espace local de l'arbre (-yaw) -> coordonnée hémi-octaédrique + 3 cellules barycentriques
        float cy = cos(inst.params.x);
        float sy = sin(inst.params.x);
        vec3  viewLocal = vec3(cy * toCamWS.x + sy * toCamWS.z, toCamWS.y, -sy * toCamWS.x + cy * toCamWS.z);
        vec2  oct       = HemiOctEncode(viewLocal);
        float gMax      = float(max(uImpostorGridSize - 1, 1));
        vec2  gPos      = clamp(oct, 0.0, 1.0) * gMax;
        vec2  baseCell  = min(floor(gPos), vec2(max(gMax - 1.0, 0.0)));
        vec2  f         = clamp(gPos - baseCell, 0.0, 1.0);

        vec2 c0 = baseCell;
        vec2 c1, c2;
        vec3 w;
        if (f.x >= f.y) {
            c1 = baseCell + vec2(1.0, 0.0);
            c2 = baseCell + vec2(1.0, 1.0);
            w  = vec3(1.0 - f.x, f.x - f.y, f.y);
        } else {
            c1 = baseCell + vec2(1.0, 1.0);
            c2 = baseCell + vec2(0.0, 1.0);
            w  = vec3(1.0 - f.y, f.x, f.y - f.x);
        }

        vec2 localXY = (hullUv * 2.0 - 1.0) * b.xy;
        vec3 posCurr = treeCenter + billRight * (localXY.x * scale) + billUp * (localXY.y * scale);
        vec3 posPrev = posCurr;

        float impWindFade = 1.0 - smoothstep(130.0, 320.0, distCam);
        if (impWindFade > 0.001) {
            vec2  stableXZ  = basePos.xz + vec2(uEnv.originChunk.xy) * CHUNK_SIZE_METERS;
            float heightRef = max(uArchetypeHeights[2] * scale, 0.4);
            float hWeight   = pow(clamp(hullUv.y, 0.0, 1.0), 1.5) * impWindFade;
            float tCurr     = envTime();
            posCurr.xz     += EvaluateTreePrimaryWindXZ(stableXZ, heightRef, hWeight, instRand, tCurr);
            if (distCam < 175.0) {
                float tPrev = tCurr - clamp(envDeltaTime(), 0.0, 0.1);
                posPrev.xz += EvaluateTreePrimaryWindXZ(stableXZ, heightRef, hWeight, instRand, tPrev);
            } else {
                posPrev = posCurr;
            }
        }

        vsOut.normal      = normalize(vec3(0.0, 0.55, 0.0) + billFwd * 0.45);
        vsOut.uv          = hullUv;
        vsOut.vertexColor = aColorWind.rgb;
        vsOut.ao          = mix(0.68, 1.0, hullUv.y);
        vsOut.leafMask    = 1.0;
        vsOut.worldY      = posCurr.y;
        vsOut.worldXZ     = posCurr.xz;
        vsOut.distCam     = distCam;
        vsOut.archetype   = archetype;
        vsOut.variant     = vIdx;
        vsOut.variation   = instRand;
        vsOut.impCell0    = c0;
        vsOut.impCell1    = c1;
        vsOut.impCell2    = c2;
        vsOut.impWeights  = w;
        vsOut.impYaw      = inst.params.x;
        vsOut.impDistCam  = distCam;
        vsOut.clipCurr    = uEnv.viewProj * vec4(posCurr, 1.0);
        vsOut.clipPrev    = uEnv.prevViewProj * vec4(posPrev, 1.0);
        gl_Position       = vsOut.clipCurr;
        return;
    }

    // Subtile morphologie par variante (les conifères utilisent désormais leur propre mesh tree_conifer.obj)
    if (archetype == FOLIAGE_TREE) {
        if (variant == 0) {
            if (uArchetypeFromAsset[2] == 0u) {
                local.xz *= 0.80;
                local.y  *= 1.10;
            }
        } else if (variant == 1) {  // feuillu tempéré
            if (uArchetypeFromAsset[2] == 0u) {
                local.xz *= mix(1.0, 1.24, smoothstep(2.0, 5.5, local.y));
                local.y  *= 0.98;
            }
        } else if (variant == 2) {  // jungle : géant large et haut
            local.xz *= (uArchetypeFromAsset[2] == 0u) ? 1.24 : 1.16;
            local.y  *= 1.16;
        } else {                    // marais / bayou : port étalé bas
            local.xz *= (uArchetypeFromAsset[2] == 0u) ? 1.22 : 1.15;
            local.y  *= 0.92;
        }
    } else if (archetype == FOLIAGE_ROCK && uArchetypeFromAsset[3] == 0u) {
        float flatScale = (variant == 1) ? 0.72 : (variant == 2 ? 1.25 : 1.0);
        local.xz *= mix(0.85, 1.18, instRand);
        local.y  *= flatScale;
    }

    local *= scale;

    // Rotation yaw par instance
    float cy = cos(inst.params.x);
    float sy = sin(inst.params.x);
    local = vec3(cy * local.x - sy * local.z, local.y, sy * local.x + cy * local.z);
    n     = normalize(vec3(cy * n.x - sy * n.z, n.y, sy * n.x + cy * n.z));

    vec2  stableXZ     = basePos.xz + vec2(uEnv.originChunk.xy) * CHUNK_SIZE_METERS;
    float windWeight   = aColorWind.a;
    float leafMask     = aFoliageMeta.x;
    float windDistFade = 1.0 - smoothstep(200.0, 240.0, distCam);

    vec3 dispCurr = vec3(0.0), tiltCurr = vec3(0.0), dispPrev = vec3(0.0), tiltPrev = vec3(0.0);
    if (distCam < 110.0) {
        float detailFade = 1.0 - smoothstep(85.0, 110.0, distCam);
        float tCurr      = envTime();
        float tPrev      = tCurr - clamp(envDeltaTime(), 0.0, 0.1);
        EvaluateWind(local, stableXZ, n, archetype, scale, instRand, windWeight, leafMask * detailFade, tCurr, dispCurr, tiltCurr);
        EvaluateWind(local, stableXZ, n, archetype, scale, instRand, windWeight, leafMask * detailFade, tPrev, dispPrev, tiltPrev);
    } else if (archetype == FOLIAGE_TREE && windDistFade > 0.001) {
        float heightRef = max(uArchetypeHeights[2] * scale, 0.4);
        vec2  dXZ       = EvaluateTreePrimaryWindXZ(stableXZ, heightRef, windWeight * windDistFade, instRand, envTime());
        dispCurr        = vec3(dXZ.x, 0.0, dXZ.y);
        dispPrev        = dispCurr;
    }

    vec3 posCurr = basePos + local + dispCurr;
    vec3 posPrev = basePos + local + dispPrev;

    vsOut.normal      = normalize(n + tiltCurr);
    vsOut.uv          = aUv;
    vsOut.vertexColor = aColorWind.rgb;
    vsOut.ao          = aFoliageMeta.y;
    vsOut.leafMask    = leafMask;
    vsOut.worldY      = posCurr.y;
    vsOut.worldXZ     = posCurr.xz;
    vsOut.distCam     = distCam;
    vsOut.archetype   = archetype;
    vsOut.variant     = variant;
    vsOut.variation   = instRand;
    vsOut.clipCurr    = uEnv.viewProj * vec4(posCurr, 1.0);
    vsOut.clipPrev    = uEnv.prevViewProj * vec4(posPrev, 1.0);
    gl_Position       = vsOut.clipCurr;
}
