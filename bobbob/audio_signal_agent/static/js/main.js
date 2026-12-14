// main.js — shared utilities for Audio Signal Processing Agent

document.addEventListener("DOMContentLoaded", () => {
    // Animate wave bars randomly on page load
    const waveBars = document.querySelectorAll(".wave-bar");
    waveBars.forEach((bar, i) => {
        setInterval(() => {
            const h = Math.floor(Math.random() * 70 + 20);
            bar.style.setProperty("--h", `${h}%`);
        }, 800 + i * 50);
    });
});
