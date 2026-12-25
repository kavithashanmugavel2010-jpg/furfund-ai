import React, { useState } from 'react'

const PAYMENT_METHODS = [
  'FPX (Maybank2u)',
  'FPX (CIMB Clicks)',
  'FPX (Public Bank)',
  'Debit / Credit Card',
  'TNG eWallet (Sandbox)',
]

export default function CheckoutModal({ target, onClose, onSuccess }) {
  const { pet, bounty } = target
  const [amount, setAmount] = useState(bounty.amount_myr)
  const [method, setMethod] = useState(PAYMENT_METHODS[0])
  const [donorLabel, setDonorLabel] = useState('Aina & Friends')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [receipt, setReceipt] = useState(null)

  const numericAmt = Math.max(0, Number(amount) || 0)
  const fee = +(numericAmt * 0.05).toFixed(2)
  const shelterNet = +(numericAmt - fee).toFixed(2)
  const matchAmt = pet.match_eligible ? +(numericAmt * pet.match_ratio).toFixed(2) : 0
  const totalImpact = +(shelterNet + matchAmt).toFixed(2)

  async function handleSubmit(e) {
    e.preventDefault()
    setError('')
    if (numericAmt < 1 || numericAmt > 2000) {
      setError('Please enter an amount between RM 1 and RM 2,000.')
      return
    }
    setLoading(true)
    try {
      const res = await fetch('/api/donations/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          pet_id: pet.pet_id,
          bounty_id: bounty.id,
          amount_myr: numericAmt,
          payment_method: method,
          donor_label: donorLabel,
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        setError(data.detail || 'Simulated checkout failed.')
      } else {
        setReceipt(data)
        onSuccess()
      }
    } catch {
      setError('Could not reach backend API. Ensure FastAPI server is running.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        {receipt ? (
          <div>
            <span className="badge badge-low">Sandbox Payment Complete</span>
            <h3 style={{ margin: '0.6rem 0 0.25rem' }}>Thank you for sponsoring {pet.name}!</h3>
            <p className="panel-sub" style={{ marginBottom: '0.85rem' }}>
              Receipt <strong>{receipt.tx_ref}</strong> recorded in the local SQLite ledger. No real money was charged.
            </p>
            <div className="split-box">
              <div className="split-row"><span>Bounty funded</span><strong>{bounty.title}</strong></div>
              <div className="split-row"><span>Net to {pet.rescuer_name} (95%)</span><strong>RM {receipt.shelter_net_myr.toFixed(2)}</strong></div>
              <div className="split-row"><span>Platform fee (5%)</span><span>RM {receipt.platform_fee_myr.toFixed(2)}</span></div>
              {receipt.matched_amount_myr > 0 && (
                <div className="split-row" style={{ color: 'var(--brand)' }}>
                  <span>Sponsor Match Bonus (+50%)</span>
                  <strong>+RM {receipt.matched_amount_myr.toFixed(2)}</strong>
                </div>
              )}
              <div className="split-row total">
                <span>Total Care Impact</span>
                <span>RM {receipt.total_impact_myr.toFixed(2)}</span>
              </div>
            </div>
            <p style={{ fontSize: '0.75rem', color: 'var(--text-soft)', marginTop: 0 }}>
              Rate limit remaining: {receipt.rate_limit_remaining} / 10 checkouts this minute.
            </p>
            <button className="btn-primary" style={{ width: '100%' }} onClick={onClose}>
              Back to Urgent Care Feed
            </button>
          </div>
        ) : (
          <form onSubmit={handleSubmit}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="badge badge-brand">Simulated Digital Checkout</span>
              <button type="button" className="btn-secondary" onClick={onClose}>Close</button>
            </div>
            <h3 style={{ margin: '0.65rem 0 0.2rem' }}>{bounty.title}</h3>
            <p className="panel-sub" style={{ marginBottom: '0.8rem' }}>
              For <strong>{pet.name}</strong> ({pet.rescuer_name} · {pet.rescuer_tier})
            </p>

            {bounty.est_risk_drop_pct > 0 && (
              <div className="badge badge-low" style={{ marginBottom: '0.8rem' }}>
                Est. -{bounty.est_risk_drop_pct}% long-stay risk (~{bounty.est_days_saved} days faster adoption)
              </div>
            )}

            <div className="field" style={{ marginBottom: '0.7rem' }}>
              <label>Contribution Amount (MYR)</label>
              <input
                type="number"
                className="input"
                min="1"
                max="2000"
                step="1"
                value={amount}
                onChange={(e) => setAmount(e.target.value)}
              />
            </div>

            <div className="field" style={{ marginBottom: '0.7rem' }}>
              <label>Simulated Payment Rail</label>
              <select className="select" value={method} onChange={(e) => setMethod(e.target.value)}>
                {PAYMENT_METHODS.map((m) => (
                  <option key={m} value={m}>{m}</option>
                ))}
              </select>
            </div>

            <div className="field" style={{ marginBottom: '0.7rem' }}>
              <label>Display Name (optional)</label>
              <input
                type="text"
                className="input"
                maxLength={48}
                value={donorLabel}
                onChange={(e) => setDonorLabel(e.target.value)}
                placeholder="Anonymous"
              />
            </div>

            <div className="split-box">
              <div className="split-row"><span>95% to Verified Shelter/Rescuer</span><strong>RM {shelterNet.toFixed(2)}</strong></div>
              <div className="split-row"><span>5% Platform Sustainability</span><span>RM {fee.toFixed(2)}</span></div>
              {pet.match_eligible && (
                <div className="split-row" style={{ color: 'var(--brand)' }}>
                  <span>Partner Match (+50% urgent boost)</span>
                  <strong>+RM {matchAmt.toFixed(2)}</strong>
                </div>
              )}
              <div className="split-row total">
                <span>Total Digital Care Impact</span>
                <span>RM {totalImpact.toFixed(2)}</span>
              </div>
            </div>

            {error && (
              <div className="warning-box" style={{ background: 'var(--danger-soft)', color: 'var(--danger)' }}>
                {error}
              </div>
            )}

            <button className="btn-primary" style={{ width: '100%' }} type="submit" disabled={loading}>
              {loading ? 'Processing sandbox payment...' : `Confirm RM ${numericAmt.toFixed(2)} (Sandbox)`}
            </button>
            <p style={{ fontSize: '0.71rem', color: 'var(--text-soft)', textAlign: 'center', marginBottom: 0 }}>
              100% digital milestone sponsorship · Zero real charges · Zero physical shipping
            </p>
          </form>
        )}
      </div>
    </div>
  )
}
