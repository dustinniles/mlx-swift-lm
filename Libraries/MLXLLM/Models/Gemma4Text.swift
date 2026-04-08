// Gemma4Text.swift
// Gemma 4 text-only inference for the E2B/E4B dense variants.
// Supports: sliding + full attention, per-layer embeddings (PLE), KV sharing,
//           ProportionalRoPE (partial_rotary_factor), logit softcapping.
// Based on mlx-lm/models/gemma4_text.py (Apple Inc.)

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

public struct Gemma4RoPEParameterSet: Codable, Sendable {
    public let ropeTheta: Float?
    public let ropeType: String?
    public let partialRotaryFactor: Float?

    enum CodingKeys: String, CodingKey {
        case ropeTheta = "rope_theta"
        case ropeType = "rope_type"
        case partialRotaryFactor = "partial_rotary_factor"
    }
}

public struct Gemma4TextConfiguration: Codable, Sendable {
    public let modelType: String
    public let hiddenSize: Int
    public let hiddenLayers: Int
    public let intermediateSize: Int
    public let attentionHeads: Int
    public let headDim: Int
    public let globalHeadDim: Int
    public let rmsNormEps: Float
    public let vocabularySize: Int
    public let vocabSizePerLayerInput: Int
    public let kvHeads: Int
    public let slidingWindow: Int
    public let maxPositionEmbeddings: Int
    public let numKVSharedLayers: Int
    public let hiddenSizePerLayerInput: Int
    public let finalLogitSoftcapping: Float
    public let layerTypes: [String]
    public let ropeParameters: [String: Gemma4RoPEParameterSet]?
    public let tieWordEmbeddings: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case headDim = "head_dim"
        case globalHeadDim = "global_head_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case vocabSizePerLayerInput = "vocab_size_per_layer_input"
        case kvHeads = "num_key_value_heads"
        case slidingWindow = "sliding_window"
        case maxPositionEmbeddings = "max_position_embeddings"
        case numKVSharedLayers = "num_kv_shared_layers"
        case hiddenSizePerLayerInput = "hidden_size_per_layer_input"
        case finalLogitSoftcapping = "final_logit_softcapping"
        case layerTypes = "layer_types"
        case ropeParameters = "rope_parameters"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    // Handle VLM config nesting: config.json wraps text_config under "text_config"
    enum TopLevelKeys: String, CodingKey {
        case textConfig = "text_config"
    }

    public init(from decoder: Decoder) throws {
        // Try nested "text_config" first (VLM format), fall back to flat (LLM format)
        let nested = try decoder.container(keyedBy: TopLevelKeys.self)
        let container: KeyedDecodingContainer<CodingKeys>
        if nested.contains(.textConfig) {
            container = try nested.nestedContainer(keyedBy: CodingKeys.self, forKey: .textConfig)
        } else {
            container = try decoder.container(keyedBy: CodingKeys.self)
        }

        modelType = (try? container.decode(String.self, forKey: .modelType)) ?? "gemma4_text"
        hiddenSize = (try? container.decode(Int.self, forKey: .hiddenSize)) ?? 2560
        hiddenLayers = (try? container.decode(Int.self, forKey: .hiddenLayers)) ?? 42
        intermediateSize = (try? container.decode(Int.self, forKey: .intermediateSize)) ?? 10240
        attentionHeads = (try? container.decode(Int.self, forKey: .attentionHeads)) ?? 8
        headDim = (try? container.decode(Int.self, forKey: .headDim)) ?? 256
        globalHeadDim = (try? container.decode(Int.self, forKey: .globalHeadDim)) ?? 512
        rmsNormEps = (try? container.decode(Float.self, forKey: .rmsNormEps)) ?? 1e-6
        vocabularySize = (try? container.decode(Int.self, forKey: .vocabularySize)) ?? 262144
        vocabSizePerLayerInput =
            (try? container.decode(Int.self, forKey: .vocabSizePerLayerInput)) ?? 262144
        kvHeads = (try? container.decode(Int.self, forKey: .kvHeads)) ?? 2
        slidingWindow = (try? container.decode(Int.self, forKey: .slidingWindow)) ?? 512
        maxPositionEmbeddings =
            (try? container.decode(Int.self, forKey: .maxPositionEmbeddings)) ?? 131072
        numKVSharedLayers = (try? container.decode(Int.self, forKey: .numKVSharedLayers)) ?? 18
        hiddenSizePerLayerInput =
            (try? container.decode(Int.self, forKey: .hiddenSizePerLayerInput)) ?? 256
        finalLogitSoftcapping =
            (try? container.decode(Float.self, forKey: .finalLogitSoftcapping)) ?? 30.0
        tieWordEmbeddings = (try? container.decode(Bool.self, forKey: .tieWordEmbeddings)) ?? true
        ropeParameters = try? container.decode(
            [String: Gemma4RoPEParameterSet].self, forKey: .ropeParameters)

        // layer_types: generate from pattern if not present in config
        if let types = try? container.decode([String].self, forKey: .layerTypes) {
            layerTypes = types
        } else {
            // Default: 5 sliding + 1 full, repeated
            let pattern = Array(repeating: "sliding_attention", count: 5) + ["full_attention"]
            layerTypes =
                (Array(repeating: pattern, count: hiddenLayers / pattern.count + 1)
                    .flatMap { $0 })
                .prefix(hiddenLayers)
                .map { $0 }
        }
    }
}

// MARK: - RMSNorm without learnable weight (value normalization)

/// Standard RMS norm with no learnable scale parameter.
/// Used for value normalization in Gemma 4 attention (matches Python rms_norm_no_scale).
private func rmsNormNoScale(_ x: MLXArray, eps: Float) -> MLXArray {
    let variance = x.square().mean(axis: -1, keepDims: true)
    return x * MLX.rsqrt(variance + eps)
}

// MARK: - Attention

class Gemma4Attention: Module {
    let nHeads: Int
    let nKVHeads: Int
    let headDim: Int        // 256 for sliding, 512 for full attention
    let isSliding: Bool
    let isKVSharedLayer: Bool
    let rmsNormEps: Float

    @ModuleInfo(key: "q_proj") var queryProj: Linear
    @ModuleInfo(key: "k_proj") var keyProj: Linear
    @ModuleInfo(key: "v_proj") var valueProj: Linear
    @ModuleInfo(key: "o_proj") var outputProj: Linear
    @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm
    @ModuleInfo var rope: RoPELayer

    init(_ config: Gemma4TextConfiguration, layerIdx: Int, isKVSharedLayer: Bool) {
        let layerType = config.layerTypes[layerIdx]
        self.isSliding = (layerType == "sliding_attention")
        self.isKVSharedLayer = isKVSharedLayer
        self.nHeads = config.attentionHeads
        self.nKVHeads = config.kvHeads
        self.rmsNormEps = config.rmsNormEps
        self.headDim = isSliding ? config.headDim : config.globalHeadDim

        let dim = config.hiddenSize

        self._queryProj.wrappedValue = Linear(dim, nHeads * headDim, bias: false)
        self._keyProj.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        self._valueProj.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        self._outputProj.wrappedValue = Linear(nHeads * headDim, dim, bias: false)

        self._queryNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._keyNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)

        // Sliding layers use standard RoPE; full-attention layers use ProportionalRoPE
        let ropeParams = config.ropeParameters?[layerType]
        let ropeTheta = ropeParams?.ropeTheta ?? (isSliding ? 10000.0 : 1_000_000.0)
        let scalingConfig: [String: StringOrNumber]? = (ropeParams != nil)
            ? {
                var d: [String: StringOrNumber] = [:]
                if let rt = ropeParams?.ropeType { d["rope_type"] = .string(rt) }
                if let prf = ropeParams?.partialRotaryFactor {
                    d["partial_rotary_factor"] = .float(prf)
                }
                return d
            }() : nil

        self.rope = initializeRope(
            dims: headDim,
            base: ropeTheta,
            traditional: false,
            scalingConfig: scalingConfig,
            maxPositionEmbeddings: config.maxPositionEmbeddings
        )

        super.init()
    }

    /// Returns (output, (keys, values), offset) for KV sharing propagation.
    /// - sharedKV: pre-computed (keys, values) from donor layer — skip K/V computation if present
    /// - offset: positional offset for RoPE; from donor layer for shared layers
    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: (any KVCache)?,
        sharedKV: (MLXArray, MLXArray)?,
        offset: Int?
    ) -> (MLXArray, (MLXArray, MLXArray)?, Int?) {
        let (B, L, _) = (x.dim(0), x.dim(1), x.dim(2))

        // Queries — always computed
        var queries = queryProj(x)
        queries = queries.reshaped(B, L, nHeads, headDim).transposed(0, 2, 1, 3)
        queries = queryNorm(queries)

        let keys: MLXArray
        let values: MLXArray
        let currentOffset: Int

        if let (sk, sv) = sharedKV {
            // KV-sharing path: reuse donor layer's already-rotated KV
            keys = sk
            values = sv
            currentOffset = offset ?? 0
        } else {
            currentOffset = cache?.offset ?? 0

            var k = keyProj(x)
            k = k.reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
            k = keyNorm(k)
            k = rope(k, offset: currentOffset)

            var v = valueProj(x)
            v = v.reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
            v = rmsNormNoScale(v, eps: rmsNormEps)

            if let cache {
                (keys, values) = cache.update(keys: k, values: v)
            } else {
                keys = k
                values = v
            }
        }

        queries = rope(queries, offset: currentOffset)

        // Gemma 4 uses scale=1.0 — Q/K norms absorb the √d_k scaling
        let output = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: 1.0, mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        let attnOutput = outputProj(output)
        let returnKV: (MLXArray, MLXArray)? = sharedKV != nil ? nil : (keys, values)
        return (attnOutput, returnKV, currentOffset)
    }
}

// MARK: - MLP

class Gemma4MLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        self._gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        self._downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        self._upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(geluApproximate(gateProj(x)) * upProj(x))
    }
}

// MARK: - Transformer Block

class Gemma4TransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttention: Gemma4Attention
    @ModuleInfo var mlp: Gemma4MLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedforwardLayerNorm: RMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayerNorm: RMSNorm

    // Per-layer input gating
    @ModuleInfo(key: "per_layer_input_gate") var perLayerInputGate: Linear
    @ModuleInfo(key: "per_layer_projection") var perLayerProjection: Linear
    @ModuleInfo(key: "post_per_layer_input_norm") var postPerLayerInputNorm: RMSNorm

    // Learnable layer scalar — [1] weight
    @ParameterInfo(key: "layer_scalar") var layerScalar: MLXArray

    let isSliding: Bool
    let hasPerLayerInput: Bool

    init(_ config: Gemma4TextConfiguration, layerIdx: Int, isKVSharedLayer: Bool) {
        let layerType = config.layerTypes[layerIdx]
        self.isSliding = (layerType == "sliding_attention")
        self.hasPerLayerInput = config.hiddenSizePerLayerInput > 0

        self._selfAttention.wrappedValue = Gemma4Attention(
            config, layerIdx: layerIdx, isKVSharedLayer: isKVSharedLayer)

        self.mlp = Gemma4MLP(
            dimensions: config.hiddenSize, hiddenDimensions: config.intermediateSize)

        let eps = config.rmsNormEps
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: eps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: eps)
        self._preFeedforwardLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: eps)
        self._postFeedforwardLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: eps)

        let pld = config.hiddenSizePerLayerInput
        self._perLayerInputGate.wrappedValue = Linear(config.hiddenSize, pld, bias: false)
        self._perLayerProjection.wrappedValue = Linear(pld, config.hiddenSize, bias: false)
        self._postPerLayerInputNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: eps)

        self._layerScalar.wrappedValue = MLXArray.ones([1])

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: (any KVCache)?,
        perLayerInput: MLXArray?,
        sharedKV: (MLXArray, MLXArray)?,
        offset: Int?
    ) -> (MLXArray, (MLXArray, MLXArray)?, Int?) {

        // Attention block
        var residual = x
        let normedX = inputLayerNorm(x)
        let (attnOut, newKV, newOffset) = selfAttention(
            normedX, mask: mask, cache: cache, sharedKV: sharedKV, offset: offset)
        var h = residual + postAttentionLayerNorm(attnOut)

        // MLP block
        residual = h
        let mlpOut = mlp(preFeedforwardLayerNorm(h))
        h = residual + postFeedforwardLayerNorm(mlpOut)

        // Per-layer input gating (PLE)
        if hasPerLayerInput, let pli = perLayerInput {
            residual = h
            let gate = geluApproximate(perLayerInputGate(h))
            let gated = perLayerProjection(gate * pli)
            h = residual + postPerLayerInputNorm(gated)
        }

        h = h * layerScalar

        return (h, newKV, newOffset)
    }
}

// MARK: - Inner Transformer Model

public class Gemma4Model: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo var layers: [Gemma4TransformerBlock]
    @ModuleInfo var norm: RMSNorm

    // Per-layer input embeddings
    @ModuleInfo(key: "embed_tokens_per_layer") var embedTokensPerLayer: Embedding
    @ModuleInfo(key: "per_layer_model_projection") var perLayerModelProjection: Linear
    @ModuleInfo(key: "per_layer_projection_norm") var perLayerProjectionNorm: RMSNorm

    let config: Gemma4TextConfiguration
    let previousKVs: [Int]          // layer i borrows KV from previousKVs[i]
    let firstKVShared: Int          // first layer index that shares KV
    let firstGlobalCacheIdx: Int    // index of a full-attention cache (for mask)
    let firstSlidingCacheIdx: Int   // index of a sliding-attention cache (for mask)

    let embedScale: Float
    let embedTokensPerLayerScale: Float
    let perLayerInputScale: Float
    let perLayerProjectionScale: Float

    init(_ config: Gemma4TextConfiguration) {
        self.config = config

        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)

        let numLayers = config.hiddenLayers
        let firstKVShared = numLayers - config.numKVSharedLayers
        self.firstKVShared = firstKVShared

        // Build KV sharing map: shared layer j borrows from the nearest donor of same type
        var previousKVs = Array(0..<numLayers)
        var kvsByType: [String: Int] = [:]
        for i in 0..<firstKVShared {
            kvsByType[config.layerTypes[i]] = i
        }
        for j in firstKVShared..<numLayers {
            previousKVs[j] = kvsByType[config.layerTypes[j]]!
        }
        self.previousKVs = previousKVs

        // Representative cache indices used to build the two attention masks
        self.firstGlobalCacheIdx =
            (0..<firstKVShared).first { config.layerTypes[$0] == "full_attention" } ?? 0
        self.firstSlidingCacheIdx =
            (0..<firstKVShared).first { config.layerTypes[$0] == "sliding_attention" } ?? 0

        self._layers.wrappedValue = (0..<numLayers).map { i in
            Gemma4TransformerBlock(config, layerIdx: i, isKVSharedLayer: i >= firstKVShared)
        }

        self.norm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)

        let pld = config.hiddenSizePerLayerInput
        let numHiddenLayersDim = numLayers * pld
        self._embedTokensPerLayer.wrappedValue = Embedding(
            embeddingCount: config.vocabSizePerLayerInput, dimensions: numHiddenLayersDim)
        self._perLayerModelProjection.wrappedValue = Linear(
            config.hiddenSize, numHiddenLayersDim, bias: false)
        self._perLayerProjectionNorm.wrappedValue = RMSNorm(
            dimensions: pld, eps: config.rmsNormEps)

        self.embedScale = sqrt(Float(config.hiddenSize))
        self.embedTokensPerLayerScale = sqrt(Float(pld))
        self.perLayerInputScale = pow(2.0, -0.5)
        self.perLayerProjectionScale = pow(Float(config.hiddenSize), -0.5)

        super.init()
    }

    /// Compute per-layer auxiliary inputs from token IDs.
    /// Returns array of length numLayers, each [B, L, hiddenSizePerLayerInput].
    private func computePerLayerInputs(_ inputs: MLXArray, hiddenStates h: MLXArray) -> [MLXArray]
    {
        let numLayers = config.hiddenLayers
        let pld = config.hiddenSizePerLayerInput

        let tokenEmbeds = embedTokensPerLayer(inputs) * embedTokensPerLayerScale
        let projected = perLayerModelProjection(h) * perLayerProjectionScale

        let (B, L, _) = (h.dim(0), h.dim(1), h.dim(2))
        let tokenReshaped = tokenEmbeds.reshaped(B, L, numLayers, pld)
        var projReshaped = projected.reshaped(B, L, numLayers, pld)
        projReshaped = perLayerProjectionNorm(projReshaped)

        let combined = (projReshaped + tokenReshaped) * perLayerInputScale
        return (0..<numLayers).map { i in combined[0..., 0..., i, 0...] }
    }

    func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]? = nil) -> MLXArray {
        var h = embedTokens(inputs) * embedScale

        let perLayerInputs = computePerLayerInputs(inputs, hiddenStates: h)

        // Build one mask per attention type (reuse across layers of same type)
        let globalMask = createAttentionMask(
            h: h,
            cache: (cache != nil && firstGlobalCacheIdx < cache!.count)
                ? cache![firstGlobalCacheIdx] : nil
        )
        let slidingMask = createAttentionMask(
            h: h,
            cache: (cache != nil && firstSlidingCacheIdx < cache!.count)
                ? cache![firstSlidingCacheIdx] : nil,
            windowSize: config.slidingWindow
        )

        // intermediates[i] = (kv from layer i, positional offset)
        var intermediates: [(kv: (MLXArray, MLXArray)?, offset: Int?)] =
            Array(repeating: (kv: nil, offset: nil), count: layers.count)

        for (i, layer) in layers.enumerated() {
            let layerCache: (any KVCache)? =
                (cache != nil && i < cache!.count) ? cache![i] : nil
            let prev = intermediates[previousKVs[i]]
            let mask = layer.isSliding ? slidingMask : globalMask

            let (newH, newKV, newOffset) = layer(
                h,
                mask: mask,
                cache: layerCache,
                perLayerInput: perLayerInputs[i],
                sharedKV: prev.kv,
                offset: prev.offset
            )
            h = newH
            // Non-shared layers expose their own KV; shared layers propagate donor's
            if newKV != nil {
                intermediates[i] = (kv: newKV, offset: newOffset)
            } else {
                intermediates[i] = prev
            }
        }

        return norm(h)
    }
}

// MARK: - Top-Level Text Model

public class Gemma4TextModel: Module, LLMModel {

    @ModuleInfo public var model: Gemma4Model
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public let config: Gemma4TextConfiguration
    public var vocabularySize: Int { config.vocabularySize }

    public init(_ config: Gemma4TextConfiguration) {
        self.config = config
        self.model = Gemma4Model(config)
        self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]? = nil) -> MLXArray {
        var out = model(inputs, cache: cache)
        out = lmHead(out)
        // Logit softcapping: tanh(x / cap) * cap
        return MLX.tanh(out / config.finalLogitSoftcapping) * config.finalLogitSoftcapping
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var processed = weights

        // Strip "language_model." prefix (VLM weight naming convention)
        let unflattened = ModuleParameters.unflattened(weights)
        if let lm = unflattened["language_model"] {
            processed = Dictionary(uniqueKeysWithValues: lm.flattened())
        }

        // Drop non-text tower weights
        processed = processed.filter {
            !$0.key.hasPrefix("vision_tower.")
                && !$0.key.hasPrefix("audio_tower.")
                && !$0.key.hasPrefix("embed_vision.")
                && !$0.key.hasPrefix("embed_audio.")
        }

        // Drop precomputed rotary embedding freqs (recomputed at init)
        processed = processed.filter { !$0.key.contains("rotary_emb") }

        // Truncate vocab-dimensioned weights to vocabularySize
        let expectedVocab = config.vocabularySize
        for key in ["model.embed_tokens.weight", "model.embed_tokens.scales",
            "model.embed_tokens.biases"]
        {
            if let tensor = processed[key], tensor.dim(0) > expectedVocab {
                processed[key] = tensor[0..<expectedVocab]
            }
        }

        // Tie lm_head to embed_tokens when lm_head is absent (tie_word_embeddings=true)
        if processed["lm_head.weight"] == nil {
            for suffix in ["weight", "scales", "biases"] {
                if let w = processed["model.embed_tokens.\(suffix)"] {
                    processed["lm_head.\(suffix)"] = w
                }
            }
        }

        return processed
    }

    public func newCache(parameters: GenerateParameters? = nil) -> [any KVCache] {
        // Only non-shared layers get caches; shared layers reuse donor KV
        let firstKVShared = config.hiddenLayers - config.numKVSharedLayers
        var caches = [any KVCache]()
        for i in 0..<firstKVShared {
            let isGlobal = config.layerTypes[i] != "sliding_attention"
            if isGlobal {
                caches.append(KVCacheSimple())
            } else {
                caches.append(RotatingKVCache(maxSize: config.slidingWindow, keep: 0))
            }
        }
        return caches
    }

    public func prepare(_ input: LMInput, cache: [any KVCache], windowSize: Int?) throws
        -> PrepareResult
    {
        return .tokens(input.text)
    }

    public var loraLayers: [Module] {
        model.layers
    }
}
