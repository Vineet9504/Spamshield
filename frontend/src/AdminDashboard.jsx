import { useCallback, useEffect, useState } from 'react'
import API_URL from './api.js'
import './AdminDashboard.css'

function AdminDashboard() {
  const [stats, setStats] = useState(null)
  const [users, setUsers] = useState([])
  const [activity, setActivity] = useState([])
  const [predictions, setPredictions] = useState([])
  const [search, setSearch] = useState('')
  const [statusFilter, setStatusFilter] = useState('all')
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const token = sessionStorage.getItem('access_token')

  const apiGet = useCallback(async (path) => {
    const response = await fetch(`${API_URL}${path}`, {
      headers: { Authorization: `Bearer ${token}` },
    })
    const data = await response.json()
    if (!response.ok) throw new Error(data.detail || 'Could not load admin data.')
    return data
  }, [token])

  const refresh = useCallback(async () => {
    setBusy(true)
    setError('')
    try {
      const [overviewData, userData, activityData, predictionData] = await Promise.all([
        apiGet('/api/admin/overview'),
        apiGet(`/api/admin/users?search=${encodeURIComponent(search)}&status=${statusFilter}&limit=200`),
        apiGet('/api/admin/activity?limit=30'),
        apiGet('/api/admin/predictions?limit=30'),
      ])
      setStats(overviewData.stats)
      setUsers(userData.users || [])
      setActivity(activityData.activity || [])
      setPredictions(predictionData.predictions || [])
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }, [apiGet, search, statusFilter])

  useEffect(() => { refresh() }, [refresh])

  async function changeStatus(user) {
    const nextStatus = user.status === 'active' ? 'blocked' : 'active'
    setNotice('')
    setError('')
    try {
      const response = await fetch(
        `${API_URL}/api/admin/users/${user.id}/status`,
        {
          method: 'PATCH',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${token}`,
          },
          body: JSON.stringify({ status: nextStatus }),
        }
      )
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not update user.')
      setNotice(`${user.email} is now ${nextStatus}.`)
      await refresh()
    } catch (err) {
      setError(err.message)
    }
  }

  const cards = stats ? [
    ['Total users', stats.total_users, 'Registered accounts'],
    ['Active users', stats.active_users, 'Can sign in'],
    ['Blocked users', stats.blocked_users, 'Access disabled'],
    ['New users · 7 days', stats.new_users_7d, 'Recent registrations'],
    ['Total analyses', stats.total_predictions, 'Messages analyzed'],
    ['Spam / phishing flags', stats.spam_predictions, 'Classifications flagged'],
    ['Analyses today', stats.predictions_today, 'Today so far'],
    ['Activity · 7 days', stats.activity_7d, 'Audit events'],
  ] : []

  return (
    <main className="admin-page">
      <header className="admin-header">
        <div>
          <div className="admin-kicker">SPAMSHIELD CONTROL CENTRE</div>
          <h1>Admin dashboard</h1>
          <p>Manage user access and review application activity.</p>
        </div>
        <button className="admin-refresh" onClick={refresh} disabled={busy}>
          {busy ? 'Refreshing…' : '↻ Refresh data'}
        </button>
      </header>

      {notice && <div className="admin-notice" role="status">{notice}</div>}
      {error && <div className="admin-error" role="alert">{error}</div>}

      <section className="admin-stats-grid">
        {cards.map(([label, value, description]) => (
          <article className="admin-stat-card" key={label}>
            <span>{label}</span>
            <strong>{value ?? '—'}</strong>
            <small>{description}</small>
          </article>
        ))}
        {!stats && busy && <div className="admin-muted">Loading dashboard statistics…</div>}
      </section>

      <section className="admin-panel">
        <div className="admin-panel-heading">
          <div>
            <h2>User management</h2>
            <p>Search registered accounts and activate or block access.</p>
          </div>
          <span className="admin-count">{users.length} shown</span>
        </div>
        <div className="admin-filters">
          <input
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Search by email address"
            aria-label="Search users by email"
          />
          <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}
            aria-label="Filter users by status">
            <option value="all">All users</option>
            <option value="active">Active</option>
            <option value="blocked">Blocked</option>
          </select>
        </div>
        <div className="admin-table-wrap">
          <table className="admin-table">
            <thead>
              <tr><th>ID</th><th>Email</th><th>Joined</th><th>Status</th><th>Access</th></tr>
            </thead>
            <tbody>
              {users.map((user) => (
                <tr key={user.id}>
                  <td>#{user.id}</td>
                  <td className="admin-email">{user.email}</td>
                  <td>{formatDate(user.created_at)}</td>
                  <td><span className={`admin-status ${user.status}`}>{user.status}</span></td>
                  <td>
                    <button
                      className={user.status === 'active' ? 'admin-action danger' : 'admin-action'}
                      onClick={() => changeStatus(user)}
                    >
                      {user.status === 'active' ? 'Block' : 'Unblock'}
                    </button>
                  </td>
                </tr>
              ))}
              {!users.length && (
                <tr><td colSpan="5" className="admin-empty">No users match this filter.</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="admin-two-columns">
        <div className="admin-panel">
          <div className="admin-panel-heading">
            <div><h2>Recent activity</h2><p>Sign-ins, registrations, and account changes.</p></div>
          </div>
          <div className="admin-activity-list">
            {activity.slice(0, 15).map((item) => (
              <div className="admin-activity-item" key={item.id}>
                <span className="admin-activity-dot" />
                <div>
                  <strong>{humanize(item.action)}</strong>
                  <p>{item.actor_email || 'System'} · {item.details || item.actor_type}</p>
                  <time>{formatDate(item.created_at)}</time>
                </div>
              </div>
            ))}
            {!activity.length && <p className="admin-muted">No activity recorded yet.</p>}
          </div>
        </div>

        <div className="admin-panel">
          <div className="admin-panel-heading">
            <div><h2>Recent message analyses</h2><p>Classification metadata only; message text is not stored.</p></div>
          </div>
          <div className="admin-prediction-list">
            {predictions.slice(0, 15).map((item) => (
              <div className="admin-prediction-item" key={item.id}>
                <div>
                  <strong>{item.prediction}</strong>
                  <p>{item.message_type.toUpperCase()} · {item.user_email || 'Unknown user'}</p>
                  <time>{formatDate(item.created_at)}</time>
                </div>
                <span>{item.model_used || 'Model'}</span>
              </div>
            ))}
            {!predictions.length && <p className="admin-muted">No analyses recorded yet.</p>}
          </div>
        </div>
      </section>
      <footer className="admin-footer">SpamShield · Administrator view</footer>
    </main>
  )
}

function formatDate(value) {
  if (!value) return '—'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString()
}

function humanize(value) {
  return String(value || 'activity').replaceAll('_', ' ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase())
}

export default AdminDashboard
