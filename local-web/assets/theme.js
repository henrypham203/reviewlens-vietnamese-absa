(() => {
  const preference = window.matchMedia('(prefers-color-scheme: dark)');
  let choice;
  try { choice = localStorage.getItem('reviewlens-theme'); } catch {}
  function apply() {
    const theme = ['light', 'dark'].includes(choice) ? choice : preference.matches ? 'dark' : 'light';
    document.documentElement.dataset.theme = theme;
    for (const button of document.querySelectorAll('[data-theme-choice]')) {
      button.setAttribute('aria-pressed', String(button.dataset.themeChoice === theme));
    }
  }
  apply();
  document.addEventListener('DOMContentLoaded', () => {
    apply();
    document.querySelectorAll('[data-theme-choice]').forEach(button => {
      button.addEventListener('click', () => {
        choice = button.dataset.themeChoice;
        try { localStorage.setItem('reviewlens-theme', choice); } catch {}
        apply();
      });
    });
  });
  preference.addEventListener('change', apply);
})();
