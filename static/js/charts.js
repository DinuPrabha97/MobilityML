/* charts.js — shared Plotly loader utility */

const PLOTLY_CONFIG = {
  displayModeBar: true,
  modeBarButtonsToRemove: ["toImage","sendDataToCloud","zoom2d","pan2d","select2d","lasso2d"],
  displaylogo: false,
  responsive: true,
};

/**
 * loadChart(elementId, apiPath, heightPx, retries)
 * Fetches chart JSON from Flask API and renders with Plotly.
 * Retries up to 3 times with exponential backoff if the server
 * is still warming up (lazy-load cold start).
 */
async function loadChart(elementId, apiPath, heightPx = 320, retries = 3) {
  const el = document.getElementById(elementId);
  if (!el) return;
  el.innerHTML = `<div class="skeleton" style="height:${heightPx}px"></div>`;

  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      const res = await fetch(apiPath);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      data.layout        = data.layout || {};
      data.layout.height = heightPx;
      data.layout.margin = data.layout.margin || { l: 44, r: 16, t: 40, b: 44 };

      el.innerHTML = "";
      Plotly.newPlot(el, data.data, data.layout, PLOTLY_CONFIG);
      return; // success — stop retrying

    } catch (e) {
      if (attempt < retries) {
        // Show waiting state and retry after backoff
        const wait = attempt * 1500;
        el.innerHTML = `<div style="height:${heightPx}px;display:flex;align-items:center;
          justify-content:center;color:#64748B;font-size:12px">
          ⏳ Loading… (attempt ${attempt}/${retries})</div>`;
        await new Promise(r => setTimeout(r, wait));
      } else {
        el.innerHTML = `<div style="height:${heightPx}px;display:flex;align-items:center;
          justify-content:center;color:#EF4444;font-size:12px;padding:1rem;text-align:center">
          ⚠ Failed to load chart<br>
          <span style="color:#64748B;margin-top:4px;display:block">
            <a href="#" onclick="loadChart('${elementId}','${apiPath}',${heightPx});return false"
               style="color:#3B82F6">↺ Retry</a>
          </span></div>`;
      }
    }
  }
}

/**
 * loadAll(chartsMap)
 * Loads charts with a stagger so the server isn't hammered
 * with all requests simultaneously during cold start.
 * chartsMap: { elementId: [apiPath, heightPx], ... }
 */
async function loadAll(chartsMap) {
  const entries = Object.entries(chartsMap);
  // Fire first two immediately (visible above the fold)
  const above = entries.slice(0, 2);
  const below  = entries.slice(2);

  above.forEach(([id, [path, h]]) => loadChart(id, path, h));

  // Stagger the rest by 300ms each so the server has breathing room
  for (let i = 0; i < below.length; i++) {
    await new Promise(r => setTimeout(r, 300));
    const [id, [path, h]] = below[i];
    loadChart(id, path, h);
  }
}