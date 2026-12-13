import { createTokenizerSim } from './tokenizer-sim.js';
import { createEmbeddingSim } from './embedding-sim.js';
import { createAttentionSim } from './attention-sim.js';
import { createSamplingSim } from './sampling-sim.js';
import { createKvCacheSim } from './kv-cache-sim.js';
import { createQuantizationSim } from './quantization-sim.js';
import { createStructuredSim } from './structured-sim.js';
import { createContextBudgetSim } from './context-budget-sim.js';
import { createHybridSearchSim } from './hybrid-search-sim.js';

export const SIMULATORS = {
  tokenizer: createTokenizerSim,
  embedding: createEmbeddingSim,
  attention: createAttentionSim,
  sampling: createSamplingSim,
  'kv-cache': createKvCacheSim,
  quantization: createQuantizationSim,
  structured: createStructuredSim,
  'context-budget': createContextBudgetSim,
  'hybrid-search': createHybridSearchSim,
};
