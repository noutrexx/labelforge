// Builds Jupyter notebooks from the percent-format sources in src/.
// `# %% INCLUDE common.py` is replaced by that file, so every notebook ships the same shared code.
// Output: notebooks/<name>.ipynb and a copy next to each Kaggle kernel-metadata.json.
//
// Usage: node tools/build_notebooks.js
const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const SRC = path.join(ROOT, 'src');
const TARGETS = {
  '01_pilot_upper_bound': '01',
  '02_pseudo_labeling': '02',
  '03_phase1_experiments': '03',
  '04_label_noise': '04',
  '05_seed_repeat_1': '05',
  '06_seed_repeat_2': '06',
  '07_active_selection': '07',
};

const read = (f) => fs.readFileSync(f, 'utf8').replace(/\r\n/g, '\n');

function toNotebook(srcFile) {
  const text = read(srcFile).replace(/^# %% INCLUDE (\S+)\n/gm, (_, f) => read(path.join(SRC, f)) + '\n');
  if (/^# %% INCLUDE/m.test(text)) throw new Error(`unresolved INCLUDE in ${srcFile}`);
  const cells = text.split(/^# %%/m).slice(1).map((chunk) => {
    const nl = chunk.indexOf('\n');
    const isMarkdown = chunk.slice(0, nl).includes('[markdown]');
    const body = chunk.slice(nl + 1).replace(/\n+$/, '');
    const lines = isMarkdown ? body.split('\n').map((l) => l.replace(/^# ?/, '')) : body.split('\n');
    const source = lines.map((l, i) => (i < lines.length - 1 ? l + '\n' : l));
    return isMarkdown
      ? { cell_type: 'markdown', metadata: {}, source }
      : { cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source };
  });
  return {
    cells,
    metadata: {
      kernelspec: { name: 'python3', display_name: 'Python 3', language: 'python' },
      language_info: { name: 'python' },
    },
    nbformat: 4,
    nbformat_minor: 5,
  };
}

for (const [name, kernelDir] of Object.entries(TARGETS)) {
  const json = JSON.stringify(toNotebook(path.join(SRC, `${name}.py`)), null, 1);
  JSON.parse(json); // sanity check
  fs.writeFileSync(path.join(ROOT, 'notebooks', `${name}.ipynb`), json);
  fs.writeFileSync(path.join(ROOT, 'kaggle', kernelDir, `${name}.ipynb`), json);
  console.log(`built ${name}.ipynb`);
}
