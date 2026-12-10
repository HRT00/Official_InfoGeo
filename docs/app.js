'use strict';
const recipe = document.getElementById('recipe');
const recipes = {
  dense_to_sues150: ['dense', 'DenseUAV-trained checkpoint · SUES-200 Testing/150'],
  university_to_sues150: ['university', 'University-1652-trained checkpoint · SUES-200 Testing/150'],
  gta_cross_area: ['gta', 'GTA-UAV checkpoint · GTA-UAV cross-area test split']
};
recipe.addEventListener('change', () => {
  const [name, note] = recipes[recipe.value];
  document.getElementById('eval-code').textContent = 'export DATA_ROOT=/path/to/datasets\nCUDA_VISIBLE_DEVICES=0 bash scripts/' + recipe.value + '.sh eval \\\n  --checkpoint /path/to/' + name + '_checkpoint.pth';
  document.getElementById('recipe-note').textContent = note;
});
for (const button of document.querySelectorAll('[data-copy]')) {
  button.hidden = false;
  button.addEventListener('click', async () => {
    const code = document.getElementById(button.dataset.copy);
    const status = document.getElementById('copy-status');
    try {
      await navigator.clipboard.writeText(code.textContent);
      status.textContent = 'Copied to clipboard.';
      const label = button.textContent;
      button.textContent = 'Copied!';
      button.disabled = true;
      setTimeout(() => { button.textContent = label; button.disabled = false; status.textContent = ''; }, 1600);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges(); selection.addRange(range);
      status.textContent = 'Clipboard unavailable. Text selected; press Ctrl+C or Command+C to copy.';
    }
  });
}
