import React from 'react'

const RISK_STYLES = {
  Critical: { bg: 'linear-gradient(135deg, #fee2e2, #fecaca)', darkBg: 'linear-gradient(135deg, #4c1d1d, #7f1d1d)', accent: '#dc2626' },
  High: { bg: 'linear-gradient(135deg, #ffedd5, #fed7aa)', darkBg: 'linear-gradient(135deg, #4a2310, #7c2d12)', accent: '#ea580c' },
  Moderate: { bg: 'linear-gradient(135deg, #fef3c7, #fde68a)', darkBg: 'linear-gradient(135deg, #45350f, #713f12)', accent: '#d97706' },
  Low: { bg: 'linear-gradient(135deg, #d1fae5, #a7f3d0)', darkBg: 'linear-gradient(135deg, #0d3a2c, #065f46)', accent: '#059669' },
}

export default function PetCardAvatar({ species, riskTier, theme }) {
  const st = RISK_STYLES[riskTier] || RISK_STYLES.Moderate
  const isDog = (species || '').toLowerCase() === 'dog'

  return (
    <div
      className="pet-avatar"
      style={{
        background: theme === 'dark' ? st.darkBg : st.bg,
        border: `1.5px solid ${st.accent}44`,
      }}
      aria-label={`${species} portrait icon`}
    >
      {isDog ? (
        <svg viewBox="0 0 64 64" width="44" height="44" fill="none">
          <ellipse cx="16" cy="24" rx="8" ry="13" transform="rotate(-18 16 24)" fill="#8b5a2b" />
          <ellipse cx="48" cy="24" rx="8" ry="13" transform="rotate(18 48 24)" fill="#8b5a2b" />
          <circle cx="32" cy="33" r="17" fill="#c68642" />
          <ellipse cx="32" cy="39" rx="10" ry="8" fill="#f3d5b5" />
          <circle cx="25" cy="29" r="2.8" fill="#1e1b18" />
          <circle cx="39" cy="29" r="2.8" fill="#1e1b18" />
          <circle cx="24" cy="28" r="1" fill="#fff" />
          <circle cx="38" cy="28" r="1" fill="#fff" />
          <ellipse cx="32" cy="36" rx="4.2" ry="3" fill="#2b211a" />
          <path d="M28 41.5c2 2.5 6 2.5 8 0" stroke="#2b211a" strokeWidth="2" strokeLinecap="round" />
        </svg>
      ) : (
        <svg viewBox="0 0 64 64" width="44" height="44" fill="none">
          <path d="M16 30 L14 11 L29 21 Z" fill="#64748b" />
          <path d="M48 30 L50 11 L35 21 Z" fill="#64748b" />
          <path d="M18 27 L17 15 L26 22 Z" fill="#fda4af" opacity="0.65" />
          <path d="M46 27 L47 15 L38 22 Z" fill="#fda4af" opacity="0.65" />
          <ellipse cx="32" cy="35" rx="18" ry="15" fill="#94a3b8" />
          <ellipse cx="32" cy="40" rx="9" ry="7" fill="#e2e8f0" />
          <circle cx="24" cy="32" r="3" fill="#0f172a" />
          <circle cx="40" cy="32" r="3" fill="#0f172a" />
          <circle cx="23" cy="31" r="1" fill="#fff" />
          <circle cx="39" cy="31" r="1" fill="#fff" />
          <path d="M29 37 L35 37 L32 40.5 Z" fill="#fb7185" />
          <path d="M10 37 L21 38 M10 42 L21 41 M43 38 L54 37 M43 41 L54 42" stroke="#334155" strokeWidth="1.4" strokeLinecap="round" />
        </svg>
      )}
    </div>
  )
}
