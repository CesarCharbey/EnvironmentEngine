// shaders/world/world_relief.glsl                                      [DEV 1]
// Couches d'altitude : socle continental (0..700 m), micro-détails anti-lissage,
// monts isolés, plateaux multi-niveaux (sans Voronoi) et montagnes alpines à grandes crêtes.
#ifndef ENV_WORLD_RELIEF_GLSL
#define ENV_WORLD_RELIEF_GLSL

// 1. Socle continental continu calibré entre 0 m et ~700 m d'altitude
float evalContinentalBase(vec2 worldPos, ClimateData c) {
    float coastWidth = mix(0.025, 0.085, c.beachAllow);
    float landMask   = smoothstep(0.30 - coastWidth * 0.5, 0.30 + coastWidth * 0.5, c.continentalness);

    float oceanDepth = mix(90.0, 4.0, smoothstep(0.05, 0.30, c.continentalness));
    float hOcean     = uOceanLevel - oceanDepth + perlin(worldPos / 350.0) * 6.0;

    vec2 regWarp = vec2(
        perlin(worldPos / (uContinentScale * 0.22) + vec2(4.3, 18.7)),
        perlin(worldPos / (uContinentScale * 0.22) + vec2(27.1, 6.2))
    ) * (uContinentScale * 0.05);
    vec2 regPos = worldPos + regWarp;

    float inlandRise = smoothstep(0.30, 0.72, c.continentalness);
    float regionRaw  = perlin(regPos / (uContinentScale * 0.42) + vec2(11.4, 27.8)) * 0.70
                     + perlin(regPos / (uContinentScale * 0.18) + vec2(61.2, 13.5)) * 0.30;
    float regionNorm = clamp(regionRaw * 1.25 + 0.5, 0.0, 1.0);

    // Paliers doux sur le socle continental (0 -> ~660 m) + larges vallées
    float tiers        = 3.0;
    float tierInput    = regionNorm * inlandRise * tiers;
    float terraced     = smoothTerrace(tierInput, 0.26) / tiers;
    float plateauShape = mix(regionNorm * inlandRise, terraced, 0.62);

    float valleyRaw   = abs(perlin(regPos / (uContinentScale * 0.26) + vec2(39.1, 82.4)));
    float valleyCut   = 1.0 - smoothstep(0.0, 0.18, valleyRaw);
    float valleyDepth = valleyCut * smoothstep(0.18, 0.55, plateauShape) * 150.0;

    float hBaseLand = uOceanLevel + 4.0
                    + plateauShape * 660.0
                    - valleyDepth
                    + (1.0 - c.beachAllow) * smoothstep(0.30, 0.36, c.continentalness) * 35.0;

    hBaseLand = max(hBaseLand, uOceanLevel + 2.0);
    return mix(hOcean, hBaseLand, landMask);
}

// 2. Micro-relief de surface & détails multi-échelles (casse l'aspect lisse/plat sur tout le terrain)
float evalSurfaceDetails(vec2 worldPos, ClimateData c) {
    float landFactor = smoothstep(0.31, 0.38, c.continentalness);
    if (landFactor <= 0.001) return 0.0;

    float relief = 0.0;
    if (c.plains > 0.01) {
        float n = clamp(fbmSmooth(worldPos / (uMountainScale * 0.60), 4) * 1.35 + 0.5, 0.0, 1.0);
        relief += c.plains * (n * 44.0);
    }
    if (c.desert > 0.01) {
        vec2 windDir = normalize(vec2(0.85, 0.52));
        vec2 perpDir = vec2(-windDir.y, windDir.x);
        float warp   = perlin(worldPos / 300.0) * 80.0;
        float phase  = (dot(worldPos, windDir) + warp) / 65.0;
        float dunes  = pow(1.0 - abs(sin(phase)), 1.5) * 22.0;
        float roll   = clamp(perlin(vec2(dot(worldPos, windDir) / 500.0, dot(worldPos, perpDir) / 220.0)) * 1.3 + 0.5, 0.0, 1.0) * 38.0;
        relief += c.desert * (dunes + roll);
    }
    if (c.forest + c.jungle > 0.01) {
        float n = clamp(fbmSmooth(worldPos / (uMountainScale * 0.48), 5) * 1.45 + 0.5, 0.0, 1.0);
        relief += (c.forest + c.jungle) * (n * 95.0);
    }

    // Couche universelle de détails multi-échelles (atténuée sur les plages douces et marais)
    float coastCalm  = smoothstep(0.32, 0.42, c.continentalness);
    float detailMask = landFactor * mix(0.25, 1.0, coastCalm) * (1.0 - 0.85 * c.swamp);
    vec2  dPos       = worldPos + vec2(fbmSmooth(worldPos / 420.0, 2), fbmSmooth(worldPos / 420.0 + vec2(9.1, 4.3), 2)) * 35.0;

    float mesoHills = fbmSmooth(dPos / 360.0 + vec2(12.7, 3.1), 3) * mix(18.0, 32.0, max(c.forest + c.jungle, c.plateauMask));
    float midRidge  = (1.0 - abs(perlin(dPos / 120.0 + vec2(5.4, 19.8)))) * 10.0 - 5.0;
    float microBump = fbmSmooth(dPos / 32.0 + vec2(41.2, 11.7), 3) * 3.8;

    return (relief + (mesoHills + midRidge + microBump) * detailMask) * landFactor;
}

// 3. Monts isolés sur le socle continental (hors massifs de plateaux / alpes)
float evalIsolatedHills(vec2 worldPos, ClimateData c) {
    float inlandFactor = smoothstep(0.38, 0.50, c.continentalness) * (1.0 - max(c.plateauMask, c.alpineMask));
    if (inlandFactor <= 0.001) return 0.0;

    vec2 warpedPos = warpCoords(worldPos);
    float spotNoise = perlin(warpedPos / (uMountainScale * 1.05) + vec2(83.2, 14.6));
    float hillMask  = smoothstep(0.26, 0.72, spotNoise);
    if (hillMask <= 0.001) return 0.0;

    float ridge   = 1.0 - abs(perlin(warpedPos / (uMountainScale * 0.42) + vec2(3.1, 7.7)) * 1.15);
    ridge         = pow(clamp(ridge, 0.0, 1.0), 1.35);
    float crinkles = fbmSmooth(warpedPos / (uMountainScale * 0.14) + vec2(19.3, 6.1), 4) * 38.0;

    return (hillMask * hillMask) * (190.0 + ridge * 410.0 + crinkles) * inlandFactor;
}

// 4. Massifs de Plateaux en 4 niveaux distincts (SANS Voronoi, relief naturel sur chaque palier)
float evalPlateauRelief(vec2 worldPos, float mask) {
    if (mask <= 0.001) return 0.0;

    float blend = smoothstep(0.0, 0.90, mask);
    blend = mix(blend, blend * blend, 0.75);
    vec2 warpedPos = warpCoords(worldPos);

    // 4 niveaux de plateaux bien marqués avec bords organiques warpés
    float macroNoise = fbmSmooth(warpedPos / (uMountainScale * 1.50), 4);
    float baseShape  = clamp(macroNoise * 1.35 + 0.5, 0.0, 1.0);
    float edgeBreak  = fbmSmooth(warpedPos / (uMountainScale * 0.34) + vec2(19.4, 7.2), 4) * 0.24
                     + perlin(warpedPos / (uMountainScale * 0.13) + vec2(3.7, 29.1)) * 0.07;

    float tiers     = 4.0;
    float tierInput = baseShape * tiers + edgeBreak;
    float terraced  = smoothTerrace(tierInput, 0.24) / tiers;
    float profile   = mix(baseShape, terraced, 0.78);

    float r         = fract(tierInput);
    float cliffMask = smoothstep(0.24, 0.48, r) * (1.0 - smoothstep(0.52, 0.76, r));
    float talusMask = smoothstep(0.12, 0.28, r) * (1.0 - smoothstep(0.30, 0.46, r));
    float flatMask  = 1.0 - clamp(cliffMask + talusMask * 0.5, 0.0, 1.0);

    // Ravines douces sur les escarpements + éboulis en pied de palier (aucun Voronoi)
    vec2 erodeWarp = vec2(
        fbmSmooth(warpedPos / (uMountainScale * 0.18) + vec2(12.3, 4.1), 2),
        fbmSmooth(warpedPos / (uMountainScale * 0.18) + vec2(7.8, 19.6), 2)
    ) * (uMountainScale * 0.045);
    vec2 erodePos = warpedPos + erodeWarp;

    float gullyA       = abs(perlin(erodePos / (uMountainScale * 0.16) + vec2(5.1, 13.7)));
    float gullies      = 1.0 - smoothstep(0.0, 0.45, gullyA);
    float erosionCarve = -gullies * (uHeightAmplitude * 0.022) * cliffMask;

    float talusNoise = clamp(fbmSmooth(erodePos / (uMountainScale * 0.08), 3) * 1.35 + 0.5, 0.0, 1.0);
    float talusH     = talusNoise * (uHeightAmplitude * 0.014) * talusMask;

    // Relief propre sur les sommets des plateaux : vallons + petites buttes + rugosité fine
    float meadowMacro = fbmSmooth(warpedPos / (uMountainScale * 0.36), 4) * (uHeightAmplitude * 0.028);
    float buttes      = pow(clamp(fbmSmooth(warpedPos / (uMountainScale * 0.22) + vec2(27.1, 8.4), 3) * 1.4 + 0.5, 0.0, 1.0), 2.0)
                      * (uHeightAmplitude * 0.024) * flatMask;
    float meadowMicro = fbmSmooth(erodePos / (uMountainScale * 0.075) + vec2(31.2, 4.8), 4) * (uHeightAmplitude * 0.010);

    float platAmp  = min(uHeightAmplitude * 0.30, 780.0);
    float plateauH = profile * platAmp + erosionCarve + talusH + meadowMacro + buttes + meadowMicro;

    // Strates horizontales subtiles sur les fronts de plateaux
    float strataScale = max(platAmp * 0.045, 12.0);
    float strataPhase = (plateauH / strataScale) + perlin(warpedPos / 420.0) * 1.1;
    float strataStep  = (strataPhase - floor(strataPhase)) - 0.5;
    plateauH -= sin(strataStep * 6.28318) * (strataScale * 0.05) * cliffMask;

    return max(0.0, plateauH) * blend;
}

// 5. Montagnes alpines en plusieurs niveaux avec grandes crêtes (style 5cc2857, SANS Voronoi)
float evalAlpineRelief(vec2 worldPos, float mask) {
    if (mask <= 0.001) return 0.0;

    float safeAmp   = min(uHeightAmplitude, uMountainScale * 0.88);
    float env       = smoothstep(0.0, 1.0, mask);
    vec2  warpedPos = warpCoords(worldPos);

    // Niveau 1 : Piémonts & vallons d'approche
    float foothillNoise = clamp(fbmSmooth(warpedPos / (uMountainScale * 1.40), 4) * 1.25 + 0.5, 0.0, 1.0);
    float tier1         = (0.04 + 0.14 * foothillNoise) * safeAmp * smoothstep(0.0, 0.55, env);

    // Niveau 2 : Épaulements / paliers d'altitude (2 niveaux de terrasses douces)
    float platNoise    = clamp(fbmSmooth(warpedPos / (uMountainScale * 0.90) + vec2(14.2, 8.7), 4) * 1.25 + 0.5, 0.0, 1.0);
    float edgeBreak    = fbmSmooth(warpedPos / (uMountainScale * 0.32) + vec2(3.1, 19.4), 3) * 0.14;
    float platPhase    = platNoise * 2.0 + edgeBreak;
    float platTerraced = smoothTerrace(platPhase, 0.34) / 2.0;
    float platProfile  = mix(platNoise, platTerraced, 0.55);
    float tier2Blend   = smoothstep(0.18, 0.72, env);
    float tier2        = (0.05 + 0.20 * platProfile) * safeAmp * tier2Blend;

    float pr            = fract(platPhase);
    float tierSlopeMask = smoothstep(0.22, 0.48, pr) * (1.0 - smoothstep(0.52, 0.78, pr));

    // Niveau 3 : Grandes crêtes alpines continues (style 5cc2857, sans Voronoi)
    float summitCluster = clamp(fbmSmooth(warpedPos / (uMountainScale * 0.95) + vec2(41.3, 27.9), 3) * 1.30 + 0.5, 0.0, 1.0);
    float tier3Blend    = smoothstep(0.32, 0.88, env) * smoothstep(0.20, 0.72, summitCluster);

    const mat2 rotTect = mat2(0.866, -0.5, 0.5, 0.866);
    vec2 tectonicPos   = (rotTect * warpedPos) * vec2(1.0, 0.80);
    vec2 ridgeFreq     = tectonicPos / (uMountainScale * 1.05);

    vec2  gradAcc;
    float ridgeGain  = min(uGain * 0.96, 0.48);
    int   effOctaves = min(uOctaves, 9);
    float ridges     = ridgedMultifractal(ridgeFreq, effOctaves, ridgeGain, gradAcc);
    float domeBase   = clamp(fbmSmooth(warpedPos / (uMountainScale * 0.78) + vec2(63.4, 18.2), 4) * 1.25 + 0.5, 0.0, 1.0);
    float tier3      = mix(domeBase * 0.55, ridges, 0.85) * (safeAmp * 0.66) * tier3Blend;

    // Érosion en larges ravines + micro-détail rocheux FBM (zéro Voronoi)
    float slopeVecLen = length(gradAcc);
    vec2 erodeWarp = vec2(
        fbmSmooth(warpedPos / (uMountainScale * 0.24) + vec2(11.3, 4.7), 3),
        fbmSmooth(warpedPos / (uMountainScale * 0.24) + vec2(23.1, 19.2), 3)
    ) * (uMountainScale * 0.045);
    vec2 erodePos = warpedPos + erodeWarp;

    float g1 = abs(perlin(erodePos / (uMountainScale * 0.17) + vec2(5.1, 13.7)));
    float g2 = abs(perlin(erodePos / (uMountainScale * 0.07) + vec2(21.4, 8.9)));
    float gullies = (1.0 - smoothstep(0.0, 0.46, g1)) * 0.65
                  + (1.0 - smoothstep(0.0, 0.40, g2)) * 0.35;
    float flankMask  = clamp(smoothstep(0.18, 0.75, slopeVecLen) * tier3Blend + tierSlopeMask * tier2Blend * 0.60, 0.0, 1.0);
    float gullyCarve = -gullies * (safeAmp * 0.025) * flankMask;

    float fineRock   = fbmSmooth(erodePos / (uMountainScale * 0.045) + vec2(37.2, 9.4), 4) * (safeAmp * 0.015) * env;
    float talusMask  = (1.0 - smoothstep(0.25, 0.80, slopeVecLen)) * tier2Blend;
    float talusNoise = clamp(fbmSmooth(erodePos / (uMountainScale * 0.065), 3) * 1.3 + 0.5, 0.0, 1.0);
    float talusH     = talusNoise * (safeAmp * 0.012) * talusMask;

    float alpineH = tier1 + tier2 + tier3 + gullyCarve + fineRock + talusH;

    if (alpineH > 260.0) {
        float strataScale = max(safeAmp * 0.035, 16.0);
        float strataPhase = (alpineH / strataScale) + perlin(warpedPos / 500.0) * 1.4;
        float strataStep  = (strataPhase - floor(strataPhase)) - 0.5;
        float strataMask  = smoothstep(260.0, 900.0, alpineH) * flankMask;
        alpineH -= sin(strataStep * 6.28318) * (strataScale * 0.04) * strataMask;
    }

    return max(0.0, alpineH);
}

#endif  // ENV_WORLD_RELIEF_GLSL
