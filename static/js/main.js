/**
 * The Lost & Found Detective — Frontend Interactions & Form Validation
 */

document.addEventListener('DOMContentLoaded', () => {
  initMobileNav();
  initFlashDismiss();
  initImageUploadPreview();
  initFormValidation();
  initLoadingTriggers();
  initWeightCalculator();
});

function initMobileNav() {
  const toggleBtn = document.getElementById('mobileMenuBtn');
  const navLinks = document.getElementById('navLinks');
  if (!toggleBtn || !navLinks) return;

  toggleBtn.addEventListener('click', () => {
    const isOpen = navLinks.classList.toggle('open');
    toggleBtn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
  });
}

function initFlashDismiss() {
  const alerts = document.querySelectorAll('.flash-container .alert');
  alerts.forEach((alert) => {
    const closeBtn = alert.querySelector('.alert-close');
    if (closeBtn) {
      closeBtn.addEventListener('click', () => alert.remove());
    }
    setTimeout(() => {
      alert.style.opacity = '0';
      alert.style.transform = 'translateY(-6px)';
      setTimeout(() => alert.remove(), 260);
    }, 6000);
  });
}

function initImageUploadPreview() {
  const dropzone = document.getElementById('uploadDropzone');
  const fileInput = document.getElementById('imageInput');
  const previewWrap = document.getElementById('uploadPreviewWrap');
  const previewImg = document.getElementById('uploadPreviewImg');
  const fileNameEl = document.getElementById('uploadFileName');
  const fileSizeEl = document.getElementById('uploadFileSize');
  const clearBtn = document.getElementById('clearImageBtn');
  const imageError = document.getElementById('imageError');

  if (!dropzone || !fileInput) return;

  const allowedTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/webp', 'image/gif'];
  const maxBytes = 5 * 1024 * 1024; // 5MB

  const showError = (msg) => {
    if (imageError) {
      imageError.textContent = msg;
      imageError.classList.add('visible');
    }
  };

  const clearError = () => {
    if (imageError) {
      imageError.textContent = '';
      imageError.classList.remove('visible');
    }
  };

  const handleFile = (file) => {
    clearError();
    if (!file) {
      if (previewWrap) previewWrap.classList.remove('visible');
      return;
    }

    if (!allowedTypes.includes(file.type)) {
      showError('Invalid image format. Please upload PNG, JPG, JPEG, WEBP, or GIF.');
      fileInput.value = '';
      if (previewWrap) previewWrap.classList.remove('visible');
      return;
    }

    if (file.size > maxBytes) {
      showError('File is too large. Maximum allowed size is 5 MB.');
      fileInput.value = '';
      if (previewWrap) previewWrap.classList.remove('visible');
      return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
      if (previewImg) previewImg.src = e.target.result;
      if (fileNameEl) fileNameEl.textContent = file.name;
      if (fileSizeEl) fileSizeEl.textContent = `${(file.size / 1024).toFixed(1)} KB`;
      if (previewWrap) previewWrap.classList.add('visible');
    };
    reader.readAsDataURL(file);
  };

  dropzone.addEventListener('click', (e) => {
    if (e.target.closest('#clearImageBtn')) return;
    fileInput.click();
  });

  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });

  dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('dragover');
  });

  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      fileInput.files = e.dataTransfer.files;
      handleFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener('change', () => {
    handleFile(fileInput.files[0]);
  });

  if (clearBtn) {
    clearBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      fileInput.value = '';
      clearError();
      if (previewImg) previewImg.src = '';
      if (previewWrap) previewWrap.classList.remove('visible');
    });
  }
}

function initFormValidation() {
  const validatedForms = document.querySelectorAll('form[data-validate="true"]');
  validatedForms.forEach((form) => {
    form.addEventListener('submit', (e) => {
      let valid = true;
      const requiredFields = form.querySelectorAll('[data-required="true"]');

      requiredFields.forEach((field) => {
        const errorEl = form.querySelector(`[data-error-for="${field.id}"]`);
        const val = (field.value || '').trim();
        const minLen = parseInt(field.getAttribute('data-minlength') || '1', 10);

        if (!val || val.length < minLen) {
          valid = false;
          field.classList.add('is-invalid');
          if (errorEl) {
            errorEl.textContent =
              minLen > 1
                ? `Please enter at least ${minLen} characters.`
                : 'This field is required.';
            errorEl.classList.add('visible');
          }
        } else {
          field.classList.remove('is-invalid');
          if (errorEl) errorEl.classList.remove('visible');
        }
      });

      if (!valid) {
        e.preventDefault();
        const firstInvalid = form.querySelector('.is-invalid');
        if (firstInvalid) firstInvalid.focus();
      } else if (form.dataset.loading === 'true') {
        showLoadingOverlay(form.dataset.loadingText || 'Running 4-Agent AI Pipeline...');
      }
    });
  });
}

function initLoadingTriggers() {
  const triggers = document.querySelectorAll('[data-loading-trigger="true"]');
  triggers.forEach((btn) => {
    btn.addEventListener('click', () => {
      showLoadingOverlay(btn.dataset.loadingText || 'Processing with AI Agents...');
    });
  });
}

function showLoadingOverlay(message) {
  const overlay = document.getElementById('loadingOverlay');
  const textEl = document.getElementById('loadingOverlayText');
  if (textEl && message) textEl.textContent = message;
  if (overlay) overlay.classList.add('active');
}

function initWeightCalculator() {
  const weightInputs = document.querySelectorAll('.ai-weight-input');
  const totalBadge = document.getElementById('weightTotalBadge');
  const submitBtn = document.getElementById('saveWeightsBtn');
  if (!weightInputs.length || !totalBadge) return;

  const updateTotal = () => {
    let sum = 0;
    weightInputs.forEach((inp) => {
      sum += parseFloat(inp.value || '0');
    });
    const rounded = Math.round(sum);
    totalBadge.textContent = `Total: ${rounded}%`;
    if (rounded === 100) {
      totalBadge.className = 'badge badge-found';
      if (submitBtn) submitBtn.disabled = false;
    } else {
      totalBadge.className = 'badge badge-lost';
      if (submitBtn) submitBtn.disabled = true;
    }
  };

  weightInputs.forEach((inp) => inp.addEventListener('input', updateTotal));
  updateTotal();
}

function confirmDelete(formId, itemName) {
  if (window.confirm(`Are you sure you want to permanently delete "${itemName}"?`)) {
    const form = document.getElementById(formId);
    if (form) form.submit();
  }
}

