#version 460 core
//  shaders/render/lightning_bolt.vert                                  [DEV 2]
//  Vertex pulling depuis SSBO_LightList : billboards orientés caméra pour chaque
//  segment de l'éclair nuage-sol, calibrés en luminance physique HDR (cd/m²).
#include "common/global_ubo.glsl"
#include "render/atmo_common.glsl"
#include "render/sky_lighting.glsl"

struct LightningSegment {
    vec4 aWidth;      // xyz = début (m), w = demi-largeur du cœur (m)
    vec4 bIntensity;  // xyz = fin (m),   w = intensité relative
    vec4 meta;        // x = revealOrder [0..1], y = isBranch (0/1), z = branchDepth, w = 0
};

layout(std430, binding = SSBO_LightList) readonly buffer LightningBoltBuffer {
    LightningSegment segments[];
};

uniform vec2  uBoltOriginShift;
uniform float uProgress;
uniform float uMainIntensity;
uniform float uBranchIntensity;
uniform float uSunScale;
uniform float uCloudBottom;

out VS_OUT {
    vec2  uv;
    vec3  worldPos;
    float linearDepth;
    float coreRatio;
    float intensity;
} vsOut;

const vec2 kQuad[6] = vec2[6](
    vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
    vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
);

void main() {
    uint idx = uint(gl_InstanceID);
    LightningSegment seg = segments[idx];

    float revealOrder = seg.meta.x;
    bool  isBranch    = seg.meta.y > 0.5;
    float envInt      = isBranch ? uBranchIntensity : uMainIntensity;
    if (revealOrder > uProgress || envInt <= 1e-4 || seg.bIntensity.w <= 1e-4) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    vec3 A = seg.aWidth.xyz     + vec3(uBoltOriginShift.x, 0.0, uBoltOriginShift.y);
    vec3 B = seg.bIntensity.xyz + vec3(uBoltOriginShift.x, 0.0, uBoltOriginShift.y);
    vec3 delta  = B - A;
    float segLen = length(delta);
    if (segLen < 1e-3) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    vec3 midP       = 0.5 * (A + B);
    vec4 clipCenter = uEnv.viewProj * vec4(midP, 1.0);
    if (clipCenter.w <= 0.5) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    vec3 cam     = envCameraPosition();
    vec3 segDir  = delta / segLen;
    vec3 viewDir = normalize(midP - cam);
    vec3 perp    = cross(segDir, viewDir);
    if (dot(perp, perp) < 1e-6) {
        perp = cross(segDir, abs(segDir.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0));
    }
    vec3 side = normalize(perp);

    float segHalfW   = max(seg.aWidth.w, 0.25);
    float pixelWorld = 2.0 * clipCenter.w * uEnv.cameraParams.z * uEnv.viewportSize.w;
    float quadHalfW  = max(segHalfW * 7.5, 10.0 * pixelWorld);
    float coreRatio  = clamp(segHalfW / quadHalfW, 0.04, 0.25);

    // Prolonge légèrement chaque segment pour assurer un raccord sans coupure aux coudes.
    float capExt = max(segHalfW * 0.50, 1.5 * pixelWorld);
    vec3  Aext   = A - segDir * capExt;
    vec3  Bext   = B + segDir * capExt;

    vec2 corner = kQuad[gl_VertexID];
    vec3 worldP = mix(Aext, Bext, corner.y * 0.5 + 0.5) + side * (corner.x * quadHalfW);
    vec4 clipV  = uEnv.viewProj * vec4(worldP, 1.0);

    // Calibrage HDR adaptatif jour/nuit (cohérent avec exposure.glsl et cloud_march.glsl).
    float skyLum     = Luminance(SkyAverage());
    float sunRef     = max(normalize(envSunDirection()).y, 0.0) * uEnv.sunDirIlluminance.w * uSunScale / PI;
    float sceneRef   = max(skyLum, max(0.18 * sunRef, 0.02));
    float nightBoost = mix(2.5, 1.0, smoothstep(0.05, 5.0, skyLum));
    float antiAlias  = clamp((segHalfW * 7.5) / quadHalfW, 0.25, 1.0);

    vsOut.uv          = corner;
    vsOut.worldPos    = worldP;
    vsOut.linearDepth = max(clipV.w, 0.01);
    vsOut.coreRatio   = coreRatio;
    vsOut.intensity   = envInt * seg.bIntensity.w * sceneRef * nightBoost * antiAlias;
    gl_Position       = clipV;
}
