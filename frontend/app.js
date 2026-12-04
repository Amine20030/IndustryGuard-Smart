let jwtToken = null;

function gw() {
  return document.getElementById("gatewayUrl").value.replace(/\/+$/, "");
}

function buildSignal(kind) {
  const arr = [];
  for (let i = 0; i < 500; i++) {
    const t = i / 500.0;
    if (kind === "normal") {
      arr.push(Math.sin(2 * Math.PI * 3 * t) + 0.05 * Math.cos(2 * Math.PI * 7 * t));
    } else {
      const shock = (i % 45 === 0) ? 4.5 : 0.0;
      arr.push(Math.sin(2 * Math.PI * 19 * t) + 0.9 * Math.sin(2 * Math.PI * 63 * t) + shock);
    }
  }
  return arr;
}

async function login() {
  const out = document.getElementById("authOut");
  const badge = document.getElementById("authBadge");
  try {
    const res = await fetch(`${gw()}/auth/token`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: document.getElementById("username").value,
        password: document.getElementById("password").value
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    jwtToken = data.access_token;
    badge.textContent = `Connecté (${data.role})`;
    badge.style.background = "#14532d";
    badge.style.color = "#86efac";
    out.textContent = JSON.stringify({ status: "OK", role: data.role, token_preview: jwtToken.slice(0, 36) + "..." }, null, 2);
  } catch (err) {
    out.textContent = "Erreur : " + err.message;
  }
}

async function runAnalysis() {
  const out = document.getElementById("analyzeOut");
  if (!jwtToken) { out.textContent = "Veuillez d'abord obtenir un JWT."; return; }
  const payload = {
    machineCode: document.getElementById("machineCode").value,
    model: document.getElementById("modelSelect").value,
    window: buildSignal(document.getElementById("signalPreset").value)
  };
  try {
    const res = await fetch(`${gw()}/api/monitoring/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "Authorization": `Bearer ${jwtToken}` },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    out.textContent = JSON.stringify(data, null, 2);
    loadAlerts();
  } catch (err) {
    out.textContent = "Erreur : " + err.message;
  }
}

async function loadAlerts() {
  const tbody = document.getElementById("alertsBody");
  if (!jwtToken) return;
  try {
    const res = await fetch(`${gw()}/api/monitoring/alerts`, {
      headers: { "Authorization": `Bearer ${jwtToken}` }
    });
    const alerts = await res.json();
    if (!Array.isArray(alerts) || alerts.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" style="color:#94a3b8">Aucune alerte enregistrée.</td></tr>';
      return;
    }
    tbody.innerHTML = alerts.map(a => `
      <tr>
        <td>${new Date(a.createdAt).toLocaleString()}</td>
        <td>${a.machineCode}</td>
        <td class="${a.severity === 'CRITICAL' ? 'status-err' : 'status-warn'}">${a.severity}</td>
        <td>${a.message}</td>
        <td>${Number(a.probability).toFixed(3)}</td>
        <td>${a.acknowledged ? '<span class="status-ok">Acquittée</span>' : 'Active'}</td>
      </tr>
    `).join("");
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" class="status-err">${err.message}</td></tr>`;
  }
}

