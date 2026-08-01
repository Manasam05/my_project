// static/js/main.js

// Dark mode toggle stored in localStorage
document.addEventListener('DOMContentLoaded', function() {
  const toggle = document.getElementById('darkToggle');
  if (toggle) {
    const current = localStorage.getItem('theme') || 'light';
    setTheme(current);
    toggle.checked = (current === 'dark');
    toggle.addEventListener('change', () => {
      setTheme(toggle.checked ? 'dark' : 'light');
    });
  }

  // Stepper for symptoms form
  const steps = document.querySelectorAll('.step');
  const nextBtns = document.querySelectorAll('.next-step');
  const prevBtns = document.querySelectorAll('.prev-step');
  let currentStep = 0;
  if (steps.length) {
    showStep(currentStep);
    nextBtns.forEach(b => b.addEventListener('click', () => { if (currentStep < steps.length-1) { currentStep++; showStep(currentStep);} }));
    prevBtns.forEach(b => b.addEventListener('click', () => { if (currentStep > 0) { currentStep--; showStep(currentStep);} }));
  }

  function showStep(i) {
    steps.forEach((s, idx) => s.style.display = idx === i ? 'block' : 'none');
    const progress = document.getElementById('progressBar');
    if (progress) progress.style.width = `${((i+1)/steps.length)*100}%`;
  }

  // Modal help card
  const helpBtn = document.getElementById('helpBtn');
  const helpModal = document.getElementById('helpModal');
  if (helpBtn && helpModal) {
    helpBtn.addEventListener('click', () => helpModal.classList.toggle('hidden'));
  }
});

function setTheme(theme) {
  const html = document.documentElement;
  if (theme === 'dark') {
    html.classList.add('dark');
    localStorage.setItem('theme', 'dark');
  } else {
    html.classList.remove('dark');
    localStorage.setItem('theme', 'light');
  }
}