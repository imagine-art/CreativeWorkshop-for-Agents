// Runs the translation engine of Firefox (bergamot-translator, WebAssembly) in Node.
// node translate.js <files folder> <en-es or ur-en,en-de> < JSON list of HTML texts > JSON list of HTML texts
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const zlib = require('zlib');

const [files, route] = process.argv.slice(2);
const texts = JSON.parse(fs.readFileSync(0, 'utf8'));
const engine = path.join(files, 'engine', 'bergamot-translator-worker');

// Firefox has these functions built in. Elsewhere the engine brings its own, under other names.
const GEMM = {
  int8_prepare_a: 'int8PrepareAFallback', int8_prepare_b: 'int8PrepareBFallback',
  int8_prepare_b_from_transposed: 'int8PrepareBFromTransposedFallback',
  int8_prepare_b_from_quantized_transposed: 'int8PrepareBFromQuantizedTransposedFallback',
  int8_prepare_bias: 'int8PrepareBiasFallback', int8_multiply_and_add_bias: 'int8MultiplyAndAddBiasFallback',
  int8_select_columns_of_b: 'int8SelectColumnsOfBFallback',
};
const CONFIG = `beam-size: 1
normalize: 1.0
word-penalty: 0
ssplit-mode: sentence
max-length-break: 128
mini-batch-words: 1024
workspace: 128
max-length-factor: 2.0
skip-cost: true
cpu-threads: 0
quiet: true
quiet-translation: true
gemm-precision: int8shiftAlphaAll
alignment: soft
`;

function memory(file, alignment) {
  const bytes = zlib.gunzipSync(fs.readFileSync(file));
  const held = new Module.AlignedMemory(bytes.length, alignment);
  held.getByteArrayView().set(bytes);
  return held;
}

function model(pair) {
  const at = (name) => path.join(files, pair, name + '.gz');
  const vocabularies = new Module.AlignedMemoryList();
  for (const name of fs.existsSync(at('vocab')) ? ['vocab'] : ['vocab-from', 'vocab-to']) vocabularies.push_back(memory(at(name), 64));
  return new Module.TranslationModel(CONFIG, memory(at('model'), 256), memory(at('shortlist'), 64), vocabularies, null);
}

function run() {
  const models = route.split(',').map(model);
  const service = new Module.BlockingService({ cacheSize: 0 });
  const input = new Module.VectorString();
  const options = new Module.VectorResponseOptions();
  for (const text of texts) {
    input.push_back(text);
    options.push_back({ alignment: false, html: true, qualityScores: false });
  }
  const found = models.length > 1 ? service.translateViaPivoting(...models, input, options) : service.translate(...models, input, options);
  fs.writeSync(1, JSON.stringify(texts.map((_, i) => found.get(i).getTranslatedText())));
}

globalThis.Module = {
  print: () => {},
  printErr: (line) => process.stderr.write(line + '\n'),
  instantiateWasm(imports, accept) {
    const gemm = Object.fromEntries(Object.entries(GEMM).map(([name, own]) => [name, (...values) => Module.asm[own](...values)]));
    WebAssembly.instantiate(fs.readFileSync(engine + '.wasm'), { ...imports, wasm_gemm: gemm }).then(({ instance }) => accept(instance));
    return {};
  },
  onRuntimeInitialized: run,
};
vm.runInThisContext(fs.readFileSync(engine + '.js', 'utf8'));
