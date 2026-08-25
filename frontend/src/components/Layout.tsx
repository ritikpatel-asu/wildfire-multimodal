import { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { api } from "../api";

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: "◆", end: true },
  { to: "/events", label: "Event Intelligence", icon: "▲" },
  { to: "/performance", label: "Model Performance", icon: "◫" },
  { to: "/data-quality", label: "Data Quality", icon: "◪" },
  { to: "/experiments", label: "Experiments", icon: "◔" },
  { to: "/live", label: "Live Inference", icon: "◉" },
];

export default function Layout() {
  const [healthy, setHealthy] = useState<boolean | null>(null);

  useEffect(() => {
    let cancelled = false;
    const check = () => {
      api
        .health()
        .then(() => !cancelled && setHealthy(true))
        .catch(() => !cancelled && setHealthy(false));
    };
    check();
    const id = setInterval(check, 15000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">🔥</div>
          <div className="brand-text">
            Wildfire Intel
            <span>Multimodal Console</span>
          </div>
        </div>
        {NAV_ITEMS.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.end}
            className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
          >
            <span className="nav-icon">{item.icon}</span>
            {item.label}
          </NavLink>
        ))}
        <div className="sidebar-footer">
          Research prototype. Confidence scores are statistical corroboration estimates, not
          operational detections.
        </div>
      </aside>
      <div className="main">
        <div className="topbar">
          <div>
            <span className="topbar-title">Wildfire Multimodal Intelligence</span>
            <span className="topbar-sub">satellite vision + social text + geospatial fusion</span>
          </div>
          <div className="health-pill">
            <span className={`dot${healthy === false ? " bad" : ""}`} />
            {healthy === null ? "checking API..." : healthy ? "API online" : "API unreachable"}
          </div>
        </div>
        <div className="content">
          <Outlet />
        </div>
      </div>
    </div>
  );
}
