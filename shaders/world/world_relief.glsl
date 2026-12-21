// shaders/world/world_relief.glsl                                      [DEV 1]
// Couches d'altitude : socle continental (0..700 m), micro-détails anti-lissage,
// monts isolés, plateaux multi-niveaux (sans Voronoi) et montagnes alpines à grandes crêtes.
#ifndef ENV_WORLD_RELIEF_GLSL
#define ENV_WORLD_RELIEF_GLSL

// Fond marin : ne dépend que de la continentalité (exact quand landMask == 0, soit continentalness < 0.25)
float evalOceanHeight(vec2 worldPos, ClimateData c) {
    float oceanDepth = mix(90.0, 4.0, smoothstep(0.05, 0.30, c.continentalness));
    return uOceanLevel - oceanDepth + perlin(worldPos / 350.0) * 6.0;
}

// 1. Socle continental continu calibré entre 0 m et ~700 m d'altitude
float evalContinentalBase(vec2 worldPos, ClimateData c) {
    float coastWidth = mix(0.025, 0.085, c.beachAllow);
    float landMask   = smoothstep(0.30 - coastWidth * 0.5, 0.30 + coastWidth * 0.5, c.continentalness);

    float hOcean = evalOceanHeight(worldPos, c);

    vec2 regWarp = vec2(
        perlin(worldPos / (uContinentScale * 0.22) + vec2(4.3, 18.7)),
        perlin(worldPos / (uContinentScale * 0.22) + vec2(27.1, 6.2))
    ) * (uContinentScale * 0.05);
    vec2 regPos = worldPos + regWarp;

    float inlandRise = smoothstep(0.30, 0.72, c.continentalness);
    float regionRaw  = perlin(regPos / (uContinentScale * 0.42) + vec2(11.4, 27.8)) * 0.70
                     + perlin(regPos / (uContinentScale * 0.18) + vec2(61.2, 13.5)) * 0.30;
    float regionNorm = softUnit(regionRaw * 2.5);

    // Paliers doux sur le socle continental (0 -> ~660 m) + larges vallées
    float tiers        = 3.0;
    float tierInput    = regionNorm * inlandRise * tiers;
    float terraced     = smoothTerrace(tierInput, 0.26) / tiers;
    float plateauShape = mix(regionNorm * inlandRise, terraced, 0.62);

    float valleyRaw   = abs(perlin(regPos / (uContinentScale * 0.26) + vec2(39.1, 82.4)));
    float valleyCut   = 1.0 - smoothstep(0.0, 0.18, valleyRaw);
    float valleyDepth = valleyCut * smoothstep(0.18, 0.55, plateauShape) * 150.0;

    float swampPlain = smoothstep(0.02, 0.45, c.swamp);
    float hBaseLand  = uOceanLevel + 4.0
                     + plateauShape * 660.0
                     - valleyDepth
                     + (1.0 - c.beachAllow) * smoothstep(0.30, 0.36, c.continentalness) * 35.0 * (1.0 - swampPlain);

    // À l'intérieur du continent (hors côtes/plages), le socle ne peut jamais redescendre jusqu'à 0 m
    float inlandFloor = uOceanLevel + 2.0 + smoothstep(0.34, 0.55, c.continentalness) * (uBeachMaxHeight + 18.0);
    hBaseLand = smoothMax(hBaseLand, inlandFloor, 18.0);

    // Aplanissement doux des plaines côtières marécageuses (synchronisé CPU/GPU avec EvalMacroBaseHeightCpu)
    float hMarshBase = max(uSwampLevel + 0.15, uOceanLevel + 0.8);
    hBaseLand        = mix(hBaseLand, hMarshBase, swampPlain);
    return mix(hOcean, hBaseLand, landMask);
}

// 2. Micro-relief de surface & détails multi-échelles (casse l'aspect lisse/plat sur tout le terrain)
float evalSurfaceDetails(vec2 worldPos, ClimateData c) {
    float landFactor = smoothstep(0.31, 0.38, c.continentalness);
    if (landFactor <= 0.001) return 0.0;

    float relief = 0.0;
    if (c.plains > 0.01) {
        float n = softUnit(fbmScaled(worldPos / (uMountainScale * 0.60), 4, uMountainScale * 0.60) * 2.7);
        relief += c.plains * (n * 44.0);
    }
    if (c.desert > 0.01) {
        vec2 windDir = normalize(vec2(0.85, 0.52));
        vec2 perpDir = vec2(-windDir.y, windDir.x);
        float warp   = perlin(worldPos / 300.0) * 80.0;
        float phase  = (dot(worldPos, windDir) + warp) / 65.0;
        float dunes  = pow(1.0 - abs(sin(phase)), 1.5) * 22.0;
        float roll   = softUnit(perlin(vec2(dot(worldPos, windDir) / 500.0, dot(worldPos, perpDir) / 220.0)) * 2.6) * 38.0;
        relief += c.desert * (dunes + roll);
    }
    if (c.forest + c.jungle > 0.01) {
        float n = softUnit(fbmScaled(worldPos / (uMountainScale * 0.48), 5, uMountainScale * 0.48) * 2.9);
        relief += (c.forest + c.jungle) * (n * 95.0);
    }

    // Ondulations douces uniquement (amorties progressivement sur les basses plaines marécageuses côtières)
    float swampDamp  = 1.0 - smoothstep(0.0, 0.48, c.swamp);
    float coastShelf = smoothstep(0.30, 0.36, c.continentalness) * (1.0 - smoothstep(0.45, 0.65, c.continentalness));
    float calmPlain  = mix(1.0, 0.28, coastShelf * smoothstep(0.42, 0.72, c.moisture) * (1.0 - max(c.plateauMask, c.alpineMask)));
    float coastCalm  = smoothstep(0.32, 0.42, c.continentalness);
    float detailMask = landFactor * mix(0.25, 1.0, coastCalm) * swampDamp * calmPlain;
    vec2  dPos       = worldPos + vec2(fbmSmooth(worldPos / 420.0, 2), fbmSmooth(worldPos / 420.0 + vec2(9.1, 4.3), 2)) * 35.0;

    float mesoHills   = fbmSmooth(dPos / 360.0 + vec2(12.7, 3.1), 2) * mix(14.0, 24.0, max(c.forest + c.jungle, c.plateauMask));
    // Micro-topographie naturelle band-limitée (buttes douces de 48 m + aspérités de 18 m, nulles en marais)
    float microHills  = fbmScaled(worldPos / 48.0 + vec2(17.4, 5.2), 3, 48.0) * 3.4 * uMicroReliefStrength;
    float microGround = fbmScaled(worldPos / 18.0 + vec2(2.8, 31.6), 2, 18.0) * 1.1 * uMicroReliefStrength;

    return (relief * swampDamp * calmPlain + (mesoHills + microHills + microGround) * detailMask) * landFactor;

}

// 3. Monts isolés sur le socle continental (hors massifs de plateaux / alpes)
float evalIsolatedHills(vec2 warpedPos, ClimateData c) {
    float inlandFactor = smoothstep(0.38, 0.50, c.continentalness)
                       * (1.0 - max(c.plateauMask, c.alpineMask))
                       * (1.0 - smoothstep(0.02, 0.35, c.swamp));
    if (inlandFactor <= 0.001) return 0.0;

    vec3  spotPg   = perlinGrad(warpedPos / (uMountainScale * 1.05) + vec2(83.2, 14.6));
    float hillMask = smoothstep(0.22, 0.78, spotPg.x);
    if (hillMask <= 0.001) return 0.0;
    float hillEnv  = hillMask * hillMask * (3.0 - 2.0 * hillMask);

    vec3  ridgePg = perlinGrad(warpedPos / (uMountainScale * 0.42) + vec2(3.1, 7.7));
    float ridgeV  = ridgePg.x * 1.15;
    float ridge   = 1.0 - abs(ridgeV);
    float ridgeExp = mix(1.25, 1.65, clamp(uRidgeSharpness * 0.5, 0.0, 1.0));
    ridge         = pow(clamp(ridge, 0.0, 1.0), ridgeExp);

    vec2  hillGrad = spotPg.yz + ridgePg.yz * (-sign(ridgeV) * 0.75);
    float flankW   = clamp(length(hillGrad) * 0.85, 0.0, 1.0) * smoothstep(0.05, 0.55, hillMask);
    float erosion  = 0.0;
    if (flankW * uErosionStrength > 0.001) {
        float ribMask;
        erosion = analyticalErosion(warpedPos, hillGrad, uMountainScale * 0.17, 3, ribMask);
    }
    float crinkles = fbmScaled(warpedPos / (uMountainScale * 0.14) + vec2(19.3, 6.1), 4, uMountainScale * 0.14) * 38.0
                   + fbmScaled(warpedPos / 26.0 + vec2(8.1, 21.4), 2, 26.0) * 10.0 * uMicroReliefStrength;

    float hillBody = smoothMax(0.0, 190.0 + ridge * 410.0 + crinkles + erosion * 34.0 * uErosionStrength * flankW, 24.0);
    return hillEnv * hillBody * inlandFactor;
}

// Base douce des massifs (piémonts + épaulements alpins + base basse fréquence des plateaux) :
// fait partie du socle macro utilisé pour tracer les réseaux fluviaux et ancrer les sources en hauteur.
float evalMacroMountainBase(vec2 warpedPos, ClimateData c) {
    float addH = 0.0;
    if (c.plateauMask > 0.001) {
        float pBlend    = smoothstep(0.0, 0.90, c.plateauMask);
        pBlend          = mix(pBlend, pBlend * pBlend, 0.75);
        float baseShape = softUnit(fbmScaled(warpedPos / (uMountainScale * 1.50), 4, uMountainScale * 1.50) * 2.7);
        float platAmp   = min(uHeightAmplitude * 0.30, 780.0);
        addH += (0.22 * baseShape * platAmp) * pBlend;
    }
    if (c.alpineMask > 0.001) {
        float safeAmp       = min(uHeightAmplitude, uMountainScale * 0.88);
        float env           = smoothstep(0.0, 1.0, c.alpineMask);
        float foothillNoise = softUnit(fbmScaled(warpedPos / (uMountainScale * 1.40), 4, uMountainScale * 1.40) * 2.5);
        float tier1         = (0.04 + 0.14 * foothillNoise) * safeAmp * smoothstep(0.0, 0.55, env);

        float platNoise   = softUnit(fbmScaled(warpedPos / (uMountainScale * 0.90) + vec2(14.2, 8.7), 4, uMountainScale * 0.90) * 2.5);
        float tier2Blend  = smoothstep(0.18, 0.72, env);
        float tier2Smooth = (0.03 + 0.09 * platNoise) * safeAmp * tier2Blend;
        addH += tier1 + tier2Smooth;
    }
    return addH;
}

// 4. Massifs de Plateaux en 4 niveaux distincts (SANS Voronoi, érosion directionnelle + talus)
float evalPlateauRelief(vec2 warpedPos, float mask) {
    if (mask <= 0.001) return 0.0;

    float blend = smoothstep(0.0, 0.90, mask);
    blend = mix(blend, blend * blend, 0.75);

    // 4 niveaux de plateaux bien marqués avec bords organiques warpés
    vec3  macroPg    = perlinGrad(warpedPos / (uMountainScale * 1.50));
    float macroNoise = fbmScaled(warpedPos / (uMountainScale * 1.50), 4, uMountainScale * 1.50);
    float baseShape  = softUnit(macroNoise * 2.7);
    vec3  edgePg     = perlinGrad(warpedPos / (uMountainScale * 0.34) + vec2(19.4, 7.2));
    float edgeBreak  = fbmScaled(warpedPos / (uMountainScale * 0.34) + vec2(19.4, 7.2), 4, uMountainScale * 0.34) * 0.24
                     + perlin(warpedPos / (uMountainScale * 0.13) + vec2(3.7, 29.1)) * 0.07;

    float tiers     = 4.0;
    float tierInput = baseShape * tiers + edgeBreak;
    float terraced  = smoothTerrace(tierInput, 0.24) / tiers;
    float profile   = mix(baseShape, terraced, 0.78);

    float r         = fract(tierInput);
    float cliffMask = smoothstep(0.24, 0.48, r) * (1.0 - smoothstep(0.52, 0.76, r));
    float talusMask = smoothstep(0.10, 0.28, r) * (1.0 - smoothstep(0.30, 0.48, r));
    float flatMask  = 1.0 - clamp(cliffMask + talusMask * 0.5, 0.0, 1.0);

    // Érosion hydraulique directionnelle orientée selon le gradient des escarpements
    vec2  escGrad      = macroPg.yz * 1.35 + edgePg.yz * 0.45;
    float erosionCarve = 0.0;
    if (cliffMask * uErosionStrength > 0.001) {
        float ribMask;
        float gullies = analyticalErosion(warpedPos, escGrad, uMountainScale * 0.14, 3, ribMask);
        erosionCarve  = gullies * (uHeightAmplitude * 0.032) * cliffMask * uErosionStrength;
    }

    float talusH = 0.0;
    if (talusMask > 0.001) {
        float talusNoise = softUnit(fbmScaled(warpedPos / (uMountainScale * 0.07), 3, uMountainScale * 0.07) * 2.7);
        talusH           = talusNoise * (uHeightAmplitude * 0.020) * talusMask * (0.5 + 0.5 * uErosionStrength);
    }

    // Relief propre sur les sommets des plateaux : vallons + petites buttes + rugosité fine
    float meadowFade  = smoothstep(0.0, 0.15, profile);
    float meadowMacro = fbmScaled(warpedPos / (uMountainScale * 0.36), 4, uMountainScale * 0.36) * (uHeightAmplitude * 0.028) * meadowFade;
    float buttes      = 0.0;
    if (flatMask > 0.001) {
        buttes = pow(softUnit(fbmScaled(warpedPos / (uMountainScale * 0.22) + vec2(27.1, 8.4), 3, uMountainScale * 0.22) * 2.8), 2.0)
               * (uHeightAmplitude * 0.024) * flatMask;
    }
    float meadowMicro = fbmScaled(warpedPos / 36.0 + vec2(31.2, 4.8), 3, 36.0) * (uHeightAmplitude * 0.008) * uMicroReliefStrength * meadowFade;

    float platAmp  = min(uHeightAmplitude * 0.30, 780.0);
    float plateauH = (profile - 0.22 * baseShape) * platAmp + erosionCarve + talusH + meadowMacro + buttes + meadowMicro;

    // Strates géologiques fracturées sur les fronts de plateaux
    float strataScale = max(platAmp * 0.045, 12.0);
    plateauH += fracturedStrata(plateauH, warpedPos, strataScale) * (strataScale * 0.14) * cliffMask * uStrataStrength;

    return plateauH * blend;
}

// 5. Montagnes alpines : grandes crêtes nettes, ravines dendritiques, cônes d'éboulis & strates fracturées
float evalAlpineRelief(vec2 warpedPos, float mask) {
    if (mask <= 0.001) return 0.0;

    float safeAmp   = min(uHeightAmplitude, uMountainScale * 0.88);
    float env       = smoothstep(0.0, 1.0, mask);

    // Niveau 2 : résidu terrassé au-dessus de l'enveloppe lisse déjà incluse dans evalMacroMountainBase
    float platNoise    = softUnit(fbmScaled(warpedPos / (uMountainScale * 0.90) + vec2(14.2, 8.7), 4, uMountainScale * 0.90) * 2.5);
    float edgeBreak    = fbmScaled(warpedPos / (uMountainScale * 0.32) + vec2(3.1, 19.4), 3, uMountainScale * 0.32) * 0.14;
    float platPhase    = platNoise * 2.0 + edgeBreak;
    float platTerraced = smoothTerrace(platPhase, 0.34) / 2.0;
    float platProfile  = mix(platNoise, platTerraced, 0.55);
    float tier2Blend   = smoothstep(0.18, 0.72, env);
    float tier2        = (0.05 + 0.20 * platProfile) * safeAmp * tier2Blend;
    float tier2Smooth  = (0.03 + 0.09 * platNoise) * safeAmp * tier2Blend;
    float tier2Detail  = tier2 - tier2Smooth;

    float pr            = fract(platPhase);
    float tierSlopeMask = smoothstep(0.22, 0.48, pr) * (1.0 - smoothstep(0.52, 0.78, pr));

    // Niveau 3 : Grandes crêtes alpines continues (>= 6 octaves band-limitées pour les arêtes)
    float summitCluster = softUnit(fbmScaled(warpedPos / (uMountainScale * 0.95) + vec2(41.3, 27.9), 3, uMountainScale * 0.95) * 2.6);
    float tier3Blend    = smoothstep(0.32, 0.88, env) * smoothstep(0.20, 0.72, summitCluster);

    const mat2 rotTect = mat2(0.866, -0.5, 0.5, 0.866);
    vec2 tectonicPos   = (rotTect * warpedPos) * vec2(1.0, 0.80);
    vec2 ridgeFreq     = tectonicPos / (uMountainScale * 1.05);

    vec2  gradAcc;
    float ridgeGain  = min(uGain * 0.96, 0.50);
    int   effOctaves = max(min(max(uOctaves, 6), 9), 3);
    float ridges     = ridgedMultifractal(ridgeFreq, effOctaves, ridgeGain, uMountainScale * 1.05, gradAcc);
    float domeBase   = softUnit(fbmScaled(warpedPos / (uMountainScale * 0.78) + vec2(63.4, 18.2), 4, uMountainScale * 0.78) * 2.5);
    float tier3      = mix(domeBase * 0.48, ridges, 0.88) * (safeAmp * 0.66) * tier3Blend;

    // Érosion hydraulique analytique orientée selon le gradient des crêtes (couloirs & nervures en V)
    vec2  worldGrad   = transpose(rotTect) * gradAcc;
    float slopeVecLen = length(worldGrad);
    float flankMask   = clamp(smoothstep(0.14, 0.68, slopeVecLen) * tier3Blend + tierSlopeMask * tier2Blend * 0.65, 0.0, 1.0);

    float gullyCarve = 0.0;
    if (flankMask * uErosionStrength > 0.001) {
        float ribMask;
        float gullies = analyticalErosion(warpedPos, worldGrad, uMountainScale * 0.20, 3, ribMask);
        gullyCarve    = gullies * (safeAmp * 0.068) * flankMask * uErosionStrength;
    }

    // Cônes d'éboulis / dépôts thermiques en pied de versants alpins
    float talusZone = smoothstep(0.06, 0.26, tier3Blend) * (1.0 - smoothstep(0.32, 0.62, tier3Blend)) * flankMask;
    float talusDep  = 0.0;
    if (talusZone * uErosionStrength > 0.001) {
        float talusNoise = softUnit(fbmScaled(warpedPos / 44.0 + vec2(13.7, 29.3), 3, 44.0) * 2.5);
        talusDep         = talusNoise * (safeAmp * 0.024) * talusZone * uErosionStrength;
    }

    // Aspérités rocheuses 3D de haute fréquence (band-limitées par LOD)
    float cragDetail = 0.0;
    if (flankMask * uMicroReliefStrength > 0.001) {
        cragDetail = fbmScaled(warpedPos / 34.0 + vec2(7.3, 19.8), 3, 34.0)
                   * (safeAmp * 0.015) * flankMask * uMicroReliefStrength;
    }

    float alpineH = tier2Detail + tier3 + gullyCarve + talusDep + cragDetail;

    if (alpineH > 120.0) {
        float strataScale = max(safeAmp * 0.038, 16.0);
        float strataMask  = smoothstep(120.0, 680.0, alpineH) * flankMask;
        alpineH += fracturedStrata(alpineH, warpedPos, strataScale) * (strataScale * 0.14) * strataMask * uStrataStrength;
    }

    return alpineH;
}

#endif  // ENV_WORLD_RELIEF_GLSL
