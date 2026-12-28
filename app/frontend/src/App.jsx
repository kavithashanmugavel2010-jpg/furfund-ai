import React, { useEffect, useState } from 'react'
import PetCardAvatar from './components/PetCardAvatar.jsx'
import CheckoutModal from './components/CheckoutModal.jsx'

const DEFAULT_STUDIO = {
  pet_type: 1,
  name: 'Kopi',
  age: 42,
  breed1: 307,
  gender: 1,
  color1: 1,
  maturity_size: 2,
  fur_length: 1,
  vaccinated: 2,
  dewormed: 2,
  sterilized: 2,
  health: 1,
  quantity: 1,
  fee: 0,
  state_code: 41326,
  photo_amt: 1,
  video_amt: 0,
  description: 'Gentle mixed-breed boy rescued near Pasar Seni. Needs vaccination and neuter support.',
  manual_collage: 0,
  manual_info_text: 0,
}

const STUDIO_PRESETS = [
  {
    label: 'Senior Unvetted Dog',
    values: {
      ...DEFAULT_STUDIO,
      pet_type: 1, name: 'Uncle Brownie', age: 126, breed1: 307,
      vaccinated: 2, dewormed: 2, sterilized: 2, health: 2, photo_amt: 0,
      description: 'Calm senior dog recovering from a paw sprain; overlooked for months.',
    },
  },
  {
    label: 'Empty-Bio Litter (Qty 4)',
    values: {
      ...DEFAULT_STUDIO,
      pet_type: 2, name: '', age: 3, breed1: 266, gender: 3, quantity: 4,
      vaccinated: 3, dewormed: 2, sterilized: 2, health: 1, photo_amt: 1,
      description: '',
    },
  },
  {
    label: 'Healthy Vetted Cat',
    values: {
      ...DEFAULT_STUDIO,
      pet_type: 2, name: 'Mochi', age: 8, breed1: 292, gender: 2, color1: 7,
      vaccinated: 1, dewormed: 1, sterilized: 1, health: 1, photo_amt: 5,
      description: 'Playful Siamese mix, litter trained, fully vaccinated and neutered.',
    },
  },
]

const BREED_OPTIONS = [
  { code: 307, label: 'Mixed Breed (Dog)' },
  { code: 109, label: 'Golden Retriever (Dog)' },
  { code: 179, label: 'Poodle (Dog)' },
  { code: 205, label: 'Shih Tzu (Dog)' },
  { code: 195, label: 'Pug (Dog)' },
  { code: 266, label: 'Domestic Short Hair (Cat)' },
  { code: 265, label: 'Domestic Medium Hair (Cat)' },
  { code: 299, label: 'Tabby (Cat)' },
  { code: 292, label: 'Siamese (Cat)' },
  { code: 285, label: 'Persian (Cat)' },
]

const STATE_OPTIONS = [
  { code: 41326, label: 'Selangor' },
  { code: 41401, label: 'Kuala Lumpur' },
  { code: 41327, label: 'Pulau Pinang' },
  { code: 41325, label: 'Johor' },
  { code: 41324, label: 'Melaka' },
  { code: 41330, label: 'Perak' },
  { code: 41342, label: 'Sarawak' },
  { code: 41345, label: 'Sabah' },
]

function riskBadgeClass(tier) {
  if (tier === 'Critical') return 'badge-critical'
  if (tier === 'High') return 'badge-high'
  if (tier === 'Moderate') return 'badge-moderate'
  return 'badge-low'
}

function createSyntheticTestPhoto(variant = 'blurry') {
  return new Promise((resolve) => {
    const canvas = document.createElement('canvas')
    canvas.width = variant === 'blurry' ? 240 : 280
    canvas.height = variant === 'blurry' ? 140 : 260
    const ctx = canvas.getContext('2d')

    if (variant === 'blurry') {
      ctx.fillStyle = '#333b42'
      ctx.fillRect(0, 0, canvas.width, canvas.height)
      ctx.filter = 'blur(5px)'
      ctx.fillStyle = '#6c757d'
      ctx.beginPath()
      ctx.ellipse(90, 82, 42, 34, 0, 0, Math.PI * 2)
      ctx.fill()
      ctx.filter = 'none'
    } else {
      ctx.fillStyle = '#dbeafe'
      ctx.fillRect(0, 0, canvas.width, canvas.height)
      ctx.fillStyle = '#b45309'
      ctx.beginPath()
      ctx.arc(140, 130, 74, 0, Math.PI * 2)
      ctx.fill()
      ctx.fillStyle = '#451a03'
      ctx.beginPath()
      ctx.arc(112, 114, 10, 0, Math.PI * 2)
      ctx.arc(168, 114, 10, 0, Math.PI * 2)
      ctx.fill()
      ctx.fillStyle = '#fff'
      ctx.beginPath()
      ctx.arc(109, 111, 3, 0, Math.PI * 2)
      ctx.arc(165, 111, 3, 0, Math.PI * 2)
      ctx.fill()
      ctx.strokeStyle = '#78350f'
      ctx.lineWidth = 3
      for (let i = 0; i < 16; i++) {
        const a = (i / 16) * Math.PI * 2
        ctx.beginPath()
        ctx.moveTo(140 + Math.cos(a) * 50, 130 + Math.sin(a) * 50)
        ctx.lineTo(140 + Math.cos(a) * 70, 130 + Math.sin(a) * 70)
        ctx.stroke()
      }
    }

    canvas.toBlob((blob) => {
      const file = new File([blob], `sample_${variant}.jpg`, { type: 'image/jpeg' })
      resolve(file)
    }, 'image/jpeg', 0.88)
  })
}

function buildSharePitch(pet) {
  const remaining = Math.max(0, Math.round((pet.target_myr || 0) - (pet.total_funded_myr || 0)))
  const url = 'https://furfund-ai.onrender.com'
  if (remaining <= 0) {
    return `🎉 ${pet.name} (${pet.species}, ${pet.state}) is 100% funded on FurFund AI! Help sponsor the next urgent shelter pet: ${url}`
  }
  return `🐾 Urgent Care Needed: ${pet.name} (${pet.species}, ${pet.state}) — ${pet.risk_tier} Risk (Urgency ${pet.urgency_score}/100). RM ${remaining} left to hit the care-bounty goal (95% goes directly to verified rescuers). Sponsor a milestone: ${url}`
}

export default function App() {
  const [theme, setTheme] = useState('light')
  const [tab, setTab] = useState('feed')
  const [copiedPetId, setCopiedPetId] = useState(null)

  async function handleCopyPitch(pet) {
    const text = buildSharePitch(pet)
    let copied = false
    if (navigator.clipboard && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text)
        copied = true
      } catch {
        copied = false
      }
    }
    if (!copied) {
      const ta = document.createElement('textarea')
      ta.value = text
      ta.setAttribute('readonly', '')
      ta.style.position = 'fixed'
      ta.style.left = '-9999px'
      document.body.appendChild(ta)
      ta.select()
      try {
        document.execCommand('copy')
      } finally {
        document.body.removeChild(ta)
      }
    }
    setCopiedPetId(pet.pet_id)
    setTimeout(() => {
      setCopiedPetId((curr) => (curr === pet.pet_id ? null : curr))
    }, 2000)
  }

  // Feed state
  const [feed, setFeed] = useState([])
  const [feedLoading, setFeedLoading] = useState(true)
  const [species, setSpecies] = useState('all')
  const [riskFilter, setRiskFilter] = useState('all')
  const [sortBy, setSortBy] = useState('priority')
  const [checkoutTarget, setCheckoutTarget] = useState(null)

  // Studio state
  const [form, setForm] = useState(DEFAULT_STUDIO)
  const [photoFile, setPhotoFile] = useState(null)
  const [photoPreview, setPhotoPreview] = useState('')
  const [studioLoading, setStudioLoading] = useState(false)
  const [studioResult, setStudioResult] = useState(null)
  const [studioError, setStudioError] = useState('')

  // Trust & Economics state
  const [trust, setTrust] = useState(null)
  const [metricsInfo, setMetricsInfo] = useState(null)
  const [econInputs, setEconInputs] = useState({
    active_users: 1000,
    conversion_rate_pct: 4.5,
    avg_donation_myr: 48,
    platform_fee_pct: 5,
  })
  const [econData, setEconData] = useState(null)

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
  }, [theme])

  async function loadFeed() {
    setFeedLoading(true)
    try {
      const q = new URLSearchParams({ species, risk_tier: riskFilter, sort_by: sortBy, limit: '18' })
      const res = await fetch(`/api/feed?${q}`)
      const data = await res.json()
      setFeed(data.items || [])
    } catch {
      setFeed([])
    } finally {
      setFeedLoading(false)
    }
  }

  async function loadTrustAndMetrics() {
    try {
      const [tRes, mRes] = await Promise.all([fetch('/api/trust'), fetch('/api/metrics')])
      setTrust(await tRes.json())
      setMetricsInfo(await mRes.json())
    } catch {
      // ignore initial offline state
    }
  }

  async function loadEconomics(inputs) {
    try {
      const q = new URLSearchParams(inputs)
      const res = await fetch(`/api/economics?${q}`)
      setEconData(await res.json())
    } catch {
      // ignore
    }
  }

  useEffect(() => {
    loadFeed()
  }, [species, riskFilter, sortBy])

  useEffect(() => {
    loadTrustAndMetrics()
  }, [])

  useEffect(() => {
    loadEconomics(econInputs)
  }, [econInputs])

  function handleFileChange(file) {
    if (!file) return
    setPhotoFile(file)
    const url = URL.createObjectURL(file)
    setPhotoPreview(url)
  }

  async function handleQuickPhoto(variant) {
    const f = await createSyntheticTestPhoto(variant)
    handleFileChange(f)
  }

  async function runStudio(e) {
    e?.preventDefault()
    setStudioLoading(true)
    setStudioError('')
    try {
      const fd = new FormData()
      Object.entries(form).forEach(([k, v]) => fd.append(k, String(v)))
      if (photoFile) {
        fd.append('photo', photoFile)
      }
      const res = await fetch('/api/studio/analyze', { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) {
        setStudioError(data.detail || 'Analysis failed.')
      } else {
        setStudioResult(data)
      }
    } catch {
      setStudioError('Backend unreachable. Please check that the API server is running.')
    } finally {
      setStudioLoading(false)
    }
  }

  const totalRaised = trust?.totals?.gross_myr || 0
  const totalMatched = trust?.totals?.matched_myr || 0
  const criticalCount = feed.filter((p) => p.risk_tier === 'Critical').length
  const avgUrgency = feed.length
    ? (feed.reduce((s, p) => s + p.urgency_score, 0) / feed.length).toFixed(1)
    : '—'

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-group">
            <div className="brand-logo" aria-hidden="true">F</div>
            <div>
              <h1 className="brand-title">FurFund AI</h1>
              <p className="brand-sub">PetFinder.my · Digital Care Bounties · CPU-Only Engine</p>
            </div>
          </div>

          <nav className="nav-tabs" aria-label="Main navigation">
            <button className={`nav-tab ${tab === 'feed' ? 'active' : ''}`} onClick={() => setTab('feed')}>
              Urgent Care Feed
            </button>
            <button className={`nav-tab ${tab === 'studio' ? 'active' : ''}`} onClick={() => setTab('studio')}>
              Rescuer Studio
            </button>
            <button className={`nav-tab ${tab === 'trust' ? 'active' : ''}`} onClick={() => setTab('trust')}>
              Trust, Safety & Cost
            </button>
          </nav>

          <button
            className="theme-btn"
            onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
            aria-label="Toggle dark or light theme"
          >
            {theme === 'light' ? 'Dark Mode' : 'Light Mode'}
          </button>
        </div>
      </header>

      <main className="container">
        <div className="provenance-banner">
          <span>
            <strong>Competition & Sandbox Notice:</strong> Models trained on official <strong>PetFinder.my – AI Fur Good</strong> Kaggle datasets (zero live scraping). Checkouts run in simulated FPX/card sandbox mode.
          </span>
          <span className="badge badge-brand">Hosting Target: &lt;$5 / mo / 1k MAU</span>
        </div>

        {/* ===================== TAB 1: DONOR FEED ===================== */}
        {tab === 'feed' && (
          <section>
            <div className="hero-row">
              <div>
                <h2 className="hero-title">Urgent Care Bounties</h2>
                <p className="hero-sub">
                  Ranked by <strong>Urgency × Intervention Impact</strong>—not cuteness—so overlooked long-stay pets get vaccinated, fed, and adopted first. 95% goes directly to verified rescuers.
                </p>
              </div>
              <button className="btn-primary" onClick={() => setTab('studio')}>
                + Test a Fresh Pet Listing
              </button>
            </div>

            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">Simulated Funds Raised</div>
                <div className="kpi-value">RM {totalRaised.toLocaleString('en-MY', { maximumFractionDigits: 0 })}</div>
                <div className="kpi-note">+RM {totalMatched.toFixed(0)} sponsor match unlocked</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Avg Feed Urgency Score</div>
                <div className="kpi-value">{avgUrgency} / 100</div>
                <div className="kpi-note">{criticalCount} critical long-stay alerts shown</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Transparent Fee Split</div>
                <div className="kpi-value">95% / 5%</div>
                <div className="kpi-note">95% shelter net · 5% hosting & safety</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">GPU / Paid API Cost</div>
                <div className="kpi-value">$0.00 / mo</div>
                <div className="kpi-note">Compact CPU LightGBM + OpenCV</div>
              </div>
            </div>

            <div className="filter-bar">
              <label>
                Species
                <select className="select" value={species} onChange={(e) => setSpecies(e.target.value)}>
                  <option value="all">All Pets</option>
                  <option value="dog">Dogs</option>
                  <option value="cat">Cats</option>
                </select>
              </label>
              <label>
                Risk Tier
                <select className="select" value={riskFilter} onChange={(e) => setRiskFilter(e.target.value)}>
                  <option value="all">All Tiers</option>
                  <option value="critical">Critical</option>
                  <option value="high">High</option>
                  <option value="moderate">Moderate</option>
                  <option value="low">Low</option>
                </select>
              </label>
              <label>
                Rank By
                <select className="select" value={sortBy} onChange={(e) => setSortBy(e.target.value)}>
                  <option value="priority">Urgency × Impact (Recommended)</option>
                  <option value="urgency">ML Urgency Score</option>
                  <option value="days">Predicted Stay Duration</option>
                  <option value="unfunded">Least Funded First</option>
                </select>
              </label>
              <span style={{ marginLeft: 'auto', fontSize: '0.78rem', color: 'var(--text-soft)' }}>
                Showing {feed.length} ranked listings
              </span>
            </div>

            {feedLoading ? (
              <div className="panel" style={{ textAlign: 'center', padding: '2.5rem' }}>
                Scoring urgent listings on CPU...
              </div>
            ) : feed.length === 0 ? (
              <div className="panel" style={{ textAlign: 'center', padding: '2.5rem' }}>
                No pets match this filter. Try resetting Species or Risk Tier.
              </div>
            ) : (
              <div className="pet-grid">
                {feed.map((pet) => (
                  <article className="pet-card" key={pet.pet_id}>
                    <div className="pet-card-top">
                      <PetCardAvatar species={pet.species} riskTier={pet.risk_tier} theme={theme} />
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <h3 className="pet-meta-title">
                          {pet.name}
                          <span className={`badge ${riskBadgeClass(pet.risk_tier)}`}>
                            {pet.risk_tier} Risk
                          </span>
                        </h3>
                        <p className="pet-meta-sub">
                          {pet.breed} · {pet.age_months} mo · {pet.gender}{pet.quantity > 1 ? ` (×${pet.quantity})` : ''} · {pet.state}
                        </p>
                        <div className="badges-row">
                          <span className={`badge ${pet.rescuer_verified ? 'badge-brand' : 'badge-neutral'}`}>
                            {pet.rescuer_verified ? 'Verified' : 'Community'} · {pet.rescuer_tier}
                          </span>
                          {pet.match_eligible && (
                            <span className="badge badge-info">+50% Match</span>
                          )}
                        </div>
                      </div>
                    </div>

                    <div className="pet-card-body">
                      <p className="pet-desc">{pet.description}</p>

                      <div className="metric-strip">
                        <div className="metric-cell">
                          <div className="m-val">{pet.urgency_score}</div>
                          <div className="m-lbl">Urgency / 100</div>
                        </div>
                        <div className="metric-cell">
                          <div className="m-val">~{Math.round(pet.estimated_stay_days)}d</div>
                          <div className="m-lbl">Est. Stay</div>
                        </div>
                        <div className="metric-cell">
                          <div className="m-val">RM {pet.monthly_care_cost.total_monthly_myr}</div>
                          <div className="m-lbl">Care / Mo</div>
                        </div>
                      </div>

                      <div className="progress-wrap">
                        <div className="progress-label">
                          <span>RM {pet.total_funded_myr.toFixed(0)} funded</span>
                          <span>{pet.funding_pct.toFixed(0)}% of RM {pet.target_myr}</span>
                        </div>
                        <div className="progress-track">
                          <div className="progress-fill" style={{ width: `${pet.funding_pct}%` }} />
                        </div>
                      </div>

                      <div className="bounty-list">
                        {pet.bounties.slice(0, 3).map((b) => {
                          const isFunded = pet.funded_bounties?.includes(b.id)
                          return (
                            <button
                              key={b.id}
                              className={`bounty-btn ${isFunded ? 'funded' : ''}`}
                              onClick={() => setCheckoutTarget({ pet, bounty: b })}
                            >
                              <div>
                                <div className="bounty-title">
                                  {isFunded ? 'Sponsored · ' : ''}{b.title}
                                </div>
                                {b.est_risk_drop_pct > 0 ? (
                                  <div className="bounty-uplift">
                                    Est. -{b.est_risk_drop_pct}% long-stay risk (~{b.est_days_saved}d faster)
                                  </div>
                                ) : (
                                  <div style={{ fontSize: '0.7rem', color: 'var(--text-soft)' }}>
                                    Direct care milestone · 95% net
                                  </div>
                                )}
                              </div>
                              <span className="bounty-amt">RM {b.amount_myr}</span>
                            </button>
                          )
                        })}
                      </div>

                      <div className="pet-footer" style={{ gap: '0.5rem', flexWrap: 'wrap' }}>
                        <span style={{ minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {pet.rescuer_name} · Vacc: {pet.vaccinated} · Neut: {pet.sterilized}
                        </span>
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => handleCopyPitch(pet)}
                          style={{
                            padding: '0.28rem 0.62rem',
                            fontSize: '0.73rem',
                            whiteSpace: 'nowrap',
                            ...(copiedPetId === pet.pet_id
                              ? { background: 'var(--success-soft)', color: 'var(--success)', borderColor: 'transparent' }
                              : {}),
                          }}
                          title="Copy ready-to-paste WhatsApp fundraising pitch"
                        >
                          {copiedPetId === pet.pet_id ? 'Copied! ✓' : 'Share Pitch'}
                        </button>
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            )}
          </section>
        )}

        {/* ===================== TAB 2: RESCUER STUDIO ===================== */}
        {tab === 'studio' && (
          <section>
            <div className="hero-row">
              <div>
                <h2 className="hero-title">Rescuer Studio (Fresh Input Tester)</h2>
                <p className="hero-sub">
                  Enter any brand-new pet listing and upload a photo to run <strong>both local ML models on CPU</strong> in real time—returning stay risk, care-bounty recommendations, and OpenCV photo coaching.
                </p>
              </div>
            </div>

            <div className="preset-row">
              <span style={{ fontSize: '0.78rem', fontWeight: 700, alignSelf: 'center', color: 'var(--text-soft)' }}>
                Quick Edge-Case Presets:
              </span>
              {STUDIO_PRESETS.map((p) => (
                <button
                  key={p.label}
                  className="btn-secondary"
                  onClick={() => setForm(p.values)}
                >
                  {p.label}
                </button>
              ))}
            </div>

            <div className="two-col">
              <form className="panel" onSubmit={runStudio}>
                <h3 className="panel-title">Listing Details</h3>
                <p className="panel-sub">Handles missing fields, extreme ages, multi-pet litters, and tiny/blurry images safely.</p>

                <div className="form-grid">
                  <div className="field">
                    <label>Species</label>
                    <select className="select" value={form.pet_type} onChange={(e) => setForm({ ...form, pet_type: Number(e.target.value) })}>
                      <option value={1}>Dog</option>
                      <option value={2}>Cat</option>
                    </select>
                  </div>
                  <div className="field">
                    <label>Pet Name (blank allowed)</label>
                    <input className="input" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="Leave blank to test" />
                  </div>
                  <div className="field">
                    <label>Age (Months, 0–240)</label>
                    <input type="number" className="input" min="0" max="240" value={form.age} onChange={(e) => setForm({ ...form, age: Number(e.target.value) })} />
                  </div>
                  <div className="field">
                    <label>Primary Breed</label>
                    <select className="select" value={form.breed1} onChange={(e) => setForm({ ...form, breed1: Number(e.target.value) })}>
                      {BREED_OPTIONS.map((b) => <option key={b.code} value={b.code}>{b.label}</option>)}
                    </select>
                  </div>
                  <div className="field">
                    <label>Vaccinated</label>
                    <select className="select" value={form.vaccinated} onChange={(e) => setForm({ ...form, vaccinated: Number(e.target.value) })}>
                      <option value={1}>Yes</option>
                      <option value={2}>No</option>
                      <option value={3}>Not Sure</option>
                    </select>
                  </div>
                  <div className="field">
                    <label>Sterilized / Neutered</label>
                    <select className="select" value={form.sterilized} onChange={(e) => setForm({ ...form, sterilized: Number(e.target.value) })}>
                      <option value={1}>Yes</option>
                      <option value={2}>No</option>
                      <option value={3}>Not Sure</option>
                    </select>
                  </div>
                  <div className="field">
                    <label>Dewormed</label>
                    <select className="select" value={form.dewormed} onChange={(e) => setForm({ ...form, dewormed: Number(e.target.value) })}>
                      <option value={1}>Yes</option>
                      <option value={2}>No</option>
                      <option value={3}>Not Sure</option>
                    </select>
                  </div>
                  <div className="field">
                    <label>Health Condition</label>
                    <select className="select" value={form.health} onChange={(e) => setForm({ ...form, health: Number(e.target.value) })}>
                      <option value={1}>Healthy</option>
                      <option value={2}>Minor Injury</option>
                      <option value={3}>Serious Injury</option>
                    </select>
                  </div>
                  <div className="field">
                    <label>Quantity (Litter size)</label>
                    <input type="number" className="input" min="1" max="30" value={form.quantity} onChange={(e) => setForm({ ...form, quantity: Number(e.target.value) })} />
                  </div>
                  <div className="field">
                    <label>Adoption Fee (MYR)</label>
                    <input type="number" className="input" min="0" max="5000" value={form.fee} onChange={(e) => setForm({ ...form, fee: Number(e.target.value) })} />
                  </div>
                  <div className="field">
                    <label>State</label>
                    <select className="select" value={form.state_code} onChange={(e) => setForm({ ...form, state_code: Number(e.target.value) })}>
                      {STATE_OPTIONS.map((s) => <option key={s.code} value={s.code}>{s.label}</option>)}
                    </select>
                  </div>
                  <div className="field">
                    <label>Photos Listed Count</label>
                    <input type="number" className="input" min="0" max="30" value={form.photo_amt} onChange={(e) => setForm({ ...form, photo_amt: Number(e.target.value) })} />
                  </div>
                  <div className="field full">
                    <label>Description (blank allowed)</label>
                    <textarea
                      className="textarea"
                      rows={3}
                      value={form.description}
                      onChange={(e) => setForm({ ...form, description: e.target.value })}
                      placeholder="Short temperament & rescue note..."
                    />
                  </div>
                  <div className="field full">
                    <label>Upload Pet Photo (Model B · OpenCV Heuristics)</label>
                    <div className="dropzone">
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                        {photoPreview ? (
                          <img src={photoPreview} alt="Upload preview" className="preview-thumb" />
                        ) : (
                          <div className="preview-thumb" style={{ display: 'grid', placeItems: 'center', fontSize: '0.7rem', color: 'var(--text-soft)', background: 'var(--bg-elevated)' }}>
                            No photo
                          </div>
                        )}
                        <div>
                          <input
                            type="file"
                            accept="image/*"
                            onChange={(e) => handleFileChange(e.target.files?.[0])}
                            style={{ fontSize: '0.78rem', maxWidth: '220px' }}
                          />
                          <div style={{ fontSize: '0.72rem', color: 'var(--text-soft)', marginTop: '0.25rem' }}>
                            Or generate a quick browser test image:
                          </div>
                          <div style={{ display: 'flex', gap: '0.4rem', marginTop: '0.3rem', flexWrap: 'wrap' }}>
                            <button type="button" className="btn-secondary" onClick={() => handleQuickPhoto('blurry')}>
                              Test Blurry / Dark
                            </button>
                            <button type="button" className="btn-secondary" onClick={() => handleQuickPhoto('crisp')}>
                              Test Crisp Portrait
                            </button>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                {studioError && (
                  <div className="warning-box" style={{ background: 'var(--danger-soft)', color: 'var(--danger)', marginTop: '0.85rem' }}>
                    {studioError}
                  </div>
                )}

                <button type="submit" className="btn-primary" style={{ width: '100%', marginTop: '1rem' }} disabled={studioLoading}>
                  {studioLoading ? 'Running CPU models...' : 'Analyze Listing & Photo'}
                </button>
              </form>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                {!studioResult ? (
                  <div className="panel" style={{ padding: '2rem', textAlign: 'center' }}>
                    <h3 className="panel-title">Ready for Real-Time CPU Scoring</h3>
                    <p className="panel-sub" style={{ marginBottom: 0 }}>
                      Click <strong>Analyze Listing & Photo</strong> (or pick a quick edge-case preset) to inspect Urgency Score, Counterfactual Care Bounties, and Photo Appeal Coaching in &lt;200 ms.
                    </p>
                  </div>
                ) : (
                  <>
                    <div className="panel">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.6rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                        <h3 className="panel-title" style={{ margin: 0 }}>Model A · Adoption Urgency</h3>
                        <span className="badge badge-brand">
                          {studioResult.total_latency_ms} ms CPU · $0.00 cost
                        </span>
                      </div>

                      {studioResult.warnings?.length > 0 && (
                        <div className="warning-box">
                          <strong>Data Quality & Edge-Case Notes</strong>
                          <ul>
                            {studioResult.warnings.map((w, i) => <li key={i}>{w}</li>)}
                          </ul>
                        </div>
                      )}

                      <div className="metric-strip" style={{ marginBottom: '0.9rem' }}>
                        <div className="metric-cell">
                          <div className="m-val">{studioResult.urgency.urgency_score}</div>
                          <div className="m-lbl">Urgency / 100</div>
                        </div>
                        <div className="metric-cell">
                          <div className="m-val">{(studioResult.urgency.long_stay_probability * 100).toFixed(1)}%</div>
                          <div className="m-lbl">P(&gt;100d stay)</div>
                        </div>
                        <div className="metric-cell">
                          <div className="m-val">~{Math.round(studioResult.urgency.estimated_stay_days)}d</div>
                          <div className="m-lbl">Est. Stay</div>
                        </div>
                      </div>

                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '0.65rem' }}>
                        <span>Recommended Monthly Care Budget:</span>
                        <strong>
                          RM {studioResult.urgency.monthly_care_cost.total_monthly_myr}
                          {' '}(Food RM {studioResult.urgency.monthly_care_cost.food_myr} · Vet RM {studioResult.urgency.monthly_care_cost.vet_myr})
                        </strong>
                      </div>

                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>Recommended Bounty</th>
                              <th>Target</th>
                              <th>Est. Uplift*</th>
                            </tr>
                          </thead>
                          <tbody>
                            {studioResult.urgency.bounties.map((b) => (
                              <tr key={b.id}>
                                <td><strong>{b.title}</strong></td>
                                <td>RM {b.amount_myr}</td>
                                <td>
                                  {b.est_risk_drop_pct > 0 ? (
                                    <span className="badge badge-low">-{b.est_risk_drop_pct}% risk · ~{b.est_days_saved}d faster</span>
                                  ) : (
                                    <span style={{ color: 'var(--text-soft)', fontSize: '0.76rem' }}>Essential upkeep</span>
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <p style={{ fontSize: '0.7rem', color: 'var(--text-soft)', marginBottom: 0 }}>
                        *Counterfactual estimates reflect observational model associations, not randomized clinical trials.
                      </p>
                    </div>

                    <div className="panel">
                      <h3 className="panel-title">Model B · Photo Appeal Coach</h3>
                      {!studioResult.photo_coach ? (
                        <p className="panel-sub" style={{ marginBottom: 0 }}>
                          Upload any JPEG/PNG photo (or use the quick browser test buttons on the left) to run instant OpenCV sharpness, lighting & composition analysis.
                        </p>
                      ) : (
                        <>
                          <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.65rem', marginBottom: '0.7rem', flexWrap: 'wrap' }}>
                            <span style={{ fontSize: '2rem', fontWeight: 800, color: 'var(--brand)' }}>
                              {studioResult.photo_coach.appeal_score}
                            </span>
                            <span style={{ color: 'var(--text-soft)', fontWeight: 600 }}>/ 100 Appeal Score</span>
                            <span className="badge badge-info">{studioResult.photo_coach.grade}</span>
                            <span className="badge badge-neutral">{studioResult.photo_coach.inference_ms} ms</span>
                          </div>

                          <div className="metric-strip" style={{ gridTemplateColumns: 'repeat(4, 1fr)', marginBottom: '0.8rem' }}>
                            <div className="metric-cell">
                              <div className="m-val">{Math.round(studioResult.photo_coach.cv_metrics.brightness)}</div>
                              <div className="m-lbl">Brightness</div>
                            </div>
                            <div className="metric-cell">
                              <div className="m-val">{Math.round(studioResult.photo_coach.cv_metrics.sharpness_laplacian)}</div>
                              <div className="m-lbl">Sharpness</div>
                            </div>
                            <div className="metric-cell">
                              <div className="m-val">{studioResult.photo_coach.cv_metrics.aspect_ratio.toFixed(2)}</div>
                              <div className="m-lbl">Aspect</div>
                            </div>
                            <div className="metric-cell">
                              <div className="m-val">{Math.round(studioResult.photo_coach.cv_metrics.center_contrast)}</div>
                              <div className="m-lbl">Contrast</div>
                            </div>
                          </div>

                          <div style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-muted)' }}>
                            Top 2 Actionable Fixes
                          </div>
                          {studioResult.photo_coach.tips.map((tip, i) => (
                            <div className="tip-card" key={i}>
                              <strong>{i + 1}. {tip.title}</strong>
                              <p>{tip.action}</p>
                            </div>
                          ))}
                        </>
                      )}
                    </div>
                  </>
                )}
              </div>
            </div>
          </section>
        )}

        {/* ===================== TAB 3: TRUST, SAFETY & ECONOMICS ===================== */}
        {tab === 'trust' && (
          <section style={{ display: 'flex', flexDirection: 'column', gap: '1.2rem' }}>
            <div>
              <h2 className="hero-title">Trust, Safety & Unit Economics</h2>
              <p className="hero-sub">
                Anti-abuse safeguards, transparent payout caps, verified model CV metrics, and live hosting-cost modeling for the <strong>$5,000 Budget Deployment Award</strong>.
              </p>
            </div>

            <div className="two-col">
              {/* Unit Economics Calculator */}
              <div className="panel">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                  <h3 className="panel-title" style={{ margin: 0 }}>Live Unit Economics Calculator</h3>
                  {econData && (
                    <span className={`badge ${econData.under_5_usd_per_1k ? 'badge-low' : 'badge-high'}`}>
                      ${econData.hosting_breakdown_usd.cost_per_1000_users_usd.toFixed(2)} / mo / 1k MAU
                    </span>
                  )}
                </div>
                <p className="panel-sub">Model monthly infrastructure cost vs. projected digital funds raised.</p>

                <div className="slider-row">
                  <div className="split-row">
                    <span>Monthly Active Users</span>
                    <strong>{econInputs.active_users.toLocaleString()}</strong>
                  </div>
                  <input
                    type="range" min="1000" max="20000" step="1000"
                    value={econInputs.active_users}
                    onChange={(e) => setEconInputs({ ...econInputs, active_users: Number(e.target.value) })}
                  />
                </div>

                <div className="slider-row">
                  <div className="split-row">
                    <span>Donor Conversion Rate</span>
                    <strong>{econInputs.conversion_rate_pct.toFixed(1)}%</strong>
                  </div>
                  <input
                    type="range" min="1" max="12" step="0.5"
                    value={econInputs.conversion_rate_pct}
                    onChange={(e) => setEconInputs({ ...econInputs, conversion_rate_pct: Number(e.target.value) })}
                  />
                </div>

                <div className="slider-row">
                  <div className="split-row">
                    <span>Avg Micro-Sponsorship (MYR)</span>
                    <strong>RM {econInputs.avg_donation_myr}</strong>
                  </div>
                  <input
                    type="range" min="15" max="150" step="5"
                    value={econInputs.avg_donation_myr}
                    onChange={(e) => setEconInputs({ ...econInputs, avg_donation_myr: Number(e.target.value) })}
                  />
                </div>

                {econData && (
                  <div className="split-box">
                    <div className="split-row"><span>Frontend Static CDN (Cloudflare/Vercel)</span><strong>${econData.hosting_breakdown_usd.frontend_cdn.toFixed(2)}</strong></div>
                    <div className="split-row"><span>CPU API Compute (Free/Hobby tier)</span><strong>${econData.hosting_breakdown_usd.api_compute_hobby.toFixed(2)}</strong></div>
                    <div className="split-row"><span>SQLite Backup / Storage</span><strong>${econData.hosting_breakdown_usd.sqlite_storage_backup.toFixed(2)}</strong></div>
                    <div className="split-row"><span>GPU / Vision LLM APIs</span><strong>$0.00</strong></div>
                    <div className="split-row total">
                      <span>Total Hosting Cost</span>
                      <span>${econData.hosting_breakdown_usd.total_monthly_usd.toFixed(2)} / mo (RM {econData.hosting_cost_myr.toFixed(0)})</span>
                    </div>
                    <div className="split-row"><span>Est. Monthly Donors</span><strong>{econData.monthly_donors}</strong></div>
                    <div className="split-row"><span>Shelter Net Funds Raised (95%)</span><strong style={{ color: 'var(--success)' }}>RM {econData.shelter_net_myr.toLocaleString()}</strong></div>
                    <div className="split-row"><span>Platform Revenue (5%)</span><strong>RM {econData.platform_revenue_myr.toLocaleString()}</strong></div>
                    <div className="split-row total" style={{ color: 'var(--brand)' }}>
                      <span>Net Funds per RM 1 Infra</span>
                      <span>RM {econData.shelter_myr_per_1_myr_infra}</span>
                    </div>
                  </div>
                )}
              </div>

              {/* Active Safeguards + Verified ML Metrics */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                <div className="panel">
                  <h3 className="panel-title">Built-in Anti-Abuse Safeguards</h3>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
                    {(trust?.safeguards || []).map((sg) => (
                      <div key={sg.name} style={{ background: 'var(--bg-subtle)', borderRadius: '10px', padding: '0.6rem 0.8rem', display: 'flex', justifyContent: 'space-between', gap: '0.75rem', alignItems: 'center' }}>
                        <div>
                          <div style={{ fontSize: '0.84rem', fontWeight: 700 }}>{sg.name}</div>
                          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{sg.detail}</div>
                        </div>
                        <span className="badge badge-low">{sg.status}</span>
                      </div>
                    ))}
                  </div>
                </div>

                {metricsInfo?.report && (
                  <div className="panel">
                    <h3 className="panel-title">Exported Model Metrics (No Leakage CV)</h3>
                    <p className="panel-sub">
                      Total joblib size:{' '}
                      <strong>
                        {(Object.values(metricsInfo.model_sizes_kb || {}).reduce((a, b) => a + b, 0) / 1024).toFixed(2)} MB
                      </strong>{' '}
                      (budget &lt; 15 MB) · Data: <code>{metricsInfo.report.data_provenance || 'petfinder_ai_fur_good'}</code>
                    </p>
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Model A (RescuerID Group CV)</th>
                            <th>QWK</th>
                            <th>ROC-AUC</th>
                            <th>Brier</th>
                          </tr>
                        </thead>
                        <tbody>
                          {metricsInfo.report.model_a_cv.map((r) => (
                            <tr key={r.Model}>
                              <td>{r.Model}</td>
                              <td><strong>{r.QWK.toFixed(3)}</strong></td>
                              <td><strong>{r.ROC_AUC_LongStay.toFixed(3)}</strong></td>
                              <td>{r.Brier_LongStay.toFixed(3)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    <div className="table-wrap" style={{ marginTop: '0.75rem' }}>
                      <table>
                        <thead>
                          <tr>
                            <th>Model B (5-Fold Pawpularity)</th>
                            <th>RMSE</th>
                            <th>MAE</th>
                          </tr>
                        </thead>
                        <tbody>
                          {metricsInfo.report.model_b_cv.map((r) => (
                            <tr key={r.Model}>
                              <td>{r.Model}</td>
                              <td><strong>{r.RMSE.toFixed(3)}</strong></td>
                              <td>{r.MAE.toFixed(3)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            </div>

            <div className="two-col">
              {/* Rescuer Caps */}
              <div className="panel">
                <h3 className="panel-title">Rescuer Monthly Payout Caps</h3>
                <p className="panel-sub">Limits blast radius of compromised or fraudulent accounts.</p>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Rescuer / Shelter</th>
                        <th>Tier</th>
                        <th>Disbursed / Cap</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(trust?.rescuer_caps || []).slice(0, 8).map((r) => {
                        const pct = Math.min(100, (r.disbursed_myr / Math.max(r.monthly_cap_myr, 1)) * 100)
                        return (
                          <tr key={r.rescuer_id}>
                            <td>
                              <strong>{r.name}</strong>
                              <div style={{ fontSize: '0.7rem', color: 'var(--text-soft)' }}>{r.state}</div>
                            </td>
                            <td>
                              <span className={`badge ${r.verified ? 'badge-brand' : 'badge-neutral'}`}>{r.tier}</span>
                            </td>
                            <td style={{ minWidth: '140px' }}>
                              <div style={{ fontSize: '0.75rem', fontWeight: 600 }}>
                                RM {r.disbursed_myr.toFixed(0)} / {r.monthly_cap_myr.toFixed(0)}
                              </div>
                              <div className="progress-track" style={{ marginTop: '0.22rem' }}>
                                <div className="progress-fill" style={{ width: `${pct}%` }} />
                              </div>
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Anomaly Flags & Ledger */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                <div className="panel">
                  <h3 className="panel-title">Anomaly Review Queue</h3>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Pet</th>
                          <th>Reason</th>
                          <th>Severity</th>
                          <th>Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(trust?.anomaly_flags || []).map((f) => (
                          <tr key={f.id}>
                            <td><code>{f.pet_id}</code></td>
                            <td>{f.reason}</td>
                            <td>
                              <span className={`badge ${f.severity === 'High' ? 'badge-critical' : f.severity === 'Medium' ? 'badge-high' : 'badge-moderate'}`}>
                                {f.severity}
                              </span>
                            </td>
                            <td>{f.status}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="panel">
                  <h3 className="panel-title">Recent Simulated Ledger</h3>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Ref</th>
                          <th>Pet / Bounty</th>
                          <th>Net (95%)</th>
                          <th>Rail</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(trust?.recent_donations || []).slice(0, 6).map((d) => (
                          <tr key={d.tx_ref}>
                            <td><code>{d.tx_ref}</code></td>
                            <td><strong>{d.pet_name}</strong> · {d.bounty_title}</td>
                            <td>RM {d.shelter_net_myr.toFixed(2)}</td>
                            <td style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{d.payment_method}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </div>
          </section>
        )}
      </main>

      <footer className="footer">
        FurFund AI · Built for the PetFinder.my – AI Fur Good Kaggle Hackathon · Purely digital simulated fundraising · Zero live scraping · CPU-only LightGBM + OpenCV
      </footer>

      {checkoutTarget && (
        <CheckoutModal
          target={checkoutTarget}
          onClose={() => setCheckoutTarget(null)}
          onSuccess={() => {
            loadFeed()
            loadTrustAndMetrics()
          }}
        />
      )}
    </div>
  )
}
