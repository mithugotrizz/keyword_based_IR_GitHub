/**
 * Smart Notes Search Engine - Vanilla JavaScript
 */

document.addEventListener("DOMContentLoaded", function () {
    // Auto-focus search input if present on the page
    const searchInput = document.querySelector(".search-input");
    if (searchInput && !searchInput.value) {
        searchInput.focus();
    }

    // Attach confirmation to delete forms
    const deleteForms = document.querySelectorAll("form.delete-form");
    deleteForms.forEach(function (form) {
        form.addEventListener("submit", function (event) {
            const confirmed = window.confirm(
                "Are you sure you want to permanently delete this document? This action cannot be undone."
            );
            if (!confirmed) {
                event.preventDefault();
            }
        });
    });

    // Dynamic label for expandable passage details
    const passageDetails = document.querySelectorAll(".passage-expand-details");
    passageDetails.forEach(function (details) {
        details.addEventListener("toggle", function () {
            const label = details.querySelector(".expand-label");
            if (label) {
                const words = label.getAttribute("data-words") || "";
                const wordSuffix = words ? " (" + words + " words)" : "";
                if (details.open) {
                    label.textContent = "▾ Hide full passage text" + wordSuffix;
                } else {
                    label.textContent = "▸ View full passage text" + wordSuffix;
                }
            }
        });
    });
});
