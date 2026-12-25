import { useEffect, useState } from 'react'
import Dashboard from './Dashboard.jsx'
import AdminDashboard from './AdminDashboard.jsx'
import API_URL from './api.js'
import './Auth.css'

const EMPTY_QUESTIONS = [
  { question_id: '', answer: '' },
  { question_id: '', answer: '' },
  { question_id: '', answer: '' },
]

function App() {
  const [mode, setMode] = useState('login')
  const [loginRole, setLoginRole] = useState('user')
  const [currentRole, setCurrentRole] = useState(
    () => sessionStorage.getItem('user_role') || 'user'
  )
  const [email, setEmail] = useState(
    () => sessionStorage.getItem('user_email') || ''
  )
  const [password, setPassword] = useState('')
  const [token, setToken] = useState(
    () => sessionStorage.getItem('access_token') || ''
  )
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [checkingSession, setCheckingSession] = useState(
    () => Boolean(sessionStorage.getItem('access_token'))
  )

  const [questionOptions, setQuestionOptions] = useState([])
  const [signupQuestions, setSignupQuestions] = useState(EMPTY_QUESTIONS)
  const [needsSecuritySetup, setNeedsSecuritySetup] = useState(false)

  const [recoveryQuestions, setRecoveryQuestions] = useState([])
  const [recoveryAnswers, setRecoveryAnswers] = useState({})
  const [resetToken, setResetToken] = useState('')
  const [newPassword, setNewPassword] = useState('')

  async function requestJson(path, body, authToken = '') {
    const response = await fetch(`${API_URL}${path}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
      },
      body: JSON.stringify(body),
    })
    const data = await response.json()
    if (!response.ok) {
      throw new Error(
        typeof data.detail === 'string' ? data.detail : 'Something went wrong.'
      )
    }
    return data
  }

  async function loadQuestionOptions() {
    const response = await fetch(`${API_URL}/api/auth/security-question-options`)
    const data = await response.json()
    if (!response.ok) throw new Error(data.detail || 'Could not load security questions.')
    setQuestionOptions(data.questions || [])
  }

  // Validate the stored token against the correct role-specific endpoint.
  useEffect(() => {
    const savedToken = sessionStorage.getItem('access_token')
    const savedRole = sessionStorage.getItem('user_role') || 'user'
    if (!savedToken) {
      setCheckingSession(false)
      return
    }

    let cancelled = false
    async function verifySession() {
      try {
        const path = savedRole === 'admin' ? '/api/admin/me' : '/api/auth/me'
        const response = await fetch(`${API_URL}${path}`, {
          headers: { Authorization: `Bearer ${savedToken}` },
        })
        if (!response.ok) {
          sessionStorage.removeItem('access_token')
          sessionStorage.removeItem('user_email')
          sessionStorage.removeItem('user_role')
          if (!cancelled) {
            setToken('')
            setEmail('')
            setCurrentRole('user')
          }
          return
        }
        const data = await response.json()
        if (!cancelled) {
          setCurrentRole(savedRole)
          if (savedRole === 'admin') {
            setEmail(data.admin.email)
            setNeedsSecuritySetup(false)
          } else {
            setEmail(data.user.email)
            setNeedsSecuritySetup(!data.user.has_security_questions)
          }
        }
      } catch {
        // Keep the saved session if the API is temporarily unavailable.
      } finally {
        if (!cancelled) setCheckingSession(false)
      }
    }
    verifySession()
    return () => { cancelled = true }
  }, [])

  useEffect(() => {
    loadQuestionOptions().catch((err) => setError(err.message))
  }, [])

  async function handleAuth(event) {
    event.preventDefault()
    setError('')
    setSuccess('')
    setBusy(true)

    try {
      if (mode === 'signup') {
        if (signupQuestions.some((item) => !item.question_id || !item.answer.trim())) {
          throw new Error('Please select three questions and enter all three answers.')
        }
        if (new Set(signupQuestions.map((item) => item.question_id)).size !== 3) {
          throw new Error('Please select three different security questions.')
        }

        const data = await requestJson('/api/auth/signup', {
          email: email.trim(),
          password,
          security_questions: signupQuestions,
        })
        setMode('login')
        setEmail(data.user.email)
        setPassword('')
        setSignupQuestions(EMPTY_QUESTIONS)
        setSuccess('Account created successfully! Please log in.')
        return
      }

      const loginPath = loginRole === 'admin' ? '/api/admin/login' : '/api/auth/login'
      const data = await requestJson(loginPath, {
        email: email.trim(),
        password,
      })
      sessionStorage.setItem('access_token', data.access_token)
      sessionStorage.setItem('user_email', data.user.email)
      sessionStorage.setItem('user_role', loginRole)
      setEmail(data.user.email)
      setToken(data.access_token)
      setCurrentRole(loginRole)
      setPassword('')
      setNeedsSecuritySetup(loginRole === 'user' && !data.user.has_security_questions)
      setError('')
      setSuccess('')
    } catch (err) {
      setError(
        err.message === 'Failed to fetch'
          ? 'Cannot connect to the Python API. Check that the backend is running.'
          : err.message
      )
    } finally {
      setBusy(false)
    }
  }

  async function beginRecovery(event) {
    event.preventDefault()
    setError('')
    setSuccess('')
    setBusy(true)
    try {
      const data = await requestJson('/api/auth/forgot-password', { email: email.trim() })
      if (!data.questions || data.questions.length !== 3) {
        throw new Error(data.message || 'Security questions are not configured for this account.')
      }
      setRecoveryQuestions(data.questions)
      setRecoveryAnswers({})
      setMode('recovery-answers')
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function verifyRecoveryAnswers(event) {
    event.preventDefault()
    setError('')
    setBusy(true)
    try {
      const answers = recoveryQuestions.map((question) => ({
        question_id: question.id,
        answer: recoveryAnswers[question.id] || '',
      }))
      const data = await requestJson('/api/auth/verify-security', {
        email: email.trim(),
        answers,
      })
      setResetToken(data.reset_token)
      setMode('reset-password')
      setSuccess('Answers verified. Set your new password.')
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function saveNewPassword(event) {
    event.preventDefault()
    setError('')
    setBusy(true)
    try {
      await requestJson('/api/auth/reset-password', {
        email: email.trim(),
        reset_token: resetToken,
        new_password: newPassword,
      })
      setMode('login')
      setPassword('')
      setNewPassword('')
      setResetToken('')
      setRecoveryQuestions([])
      setSuccess('Password changed successfully. Please log in with your new password.')
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function saveExistingUserQuestions(event) {
    event.preventDefault()
    setError('')
    setBusy(true)
    try {
      if (signupQuestions.some((item) => !item.question_id || !item.answer.trim())) {
        throw new Error('Please select three questions and enter all three answers.')
      }
      if (new Set(signupQuestions.map((item) => item.question_id)).size !== 3) {
        throw new Error('Please select three different security questions.')
      }
      await requestJson(
        '/api/auth/security-questions/setup',
        signupQuestions,
        token
      )
      setNeedsSecuritySetup(false)
      setSignupQuestions(EMPTY_QUESTIONS)
      setSuccess('')
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  function logout() {
    sessionStorage.removeItem('access_token')
    sessionStorage.removeItem('user_email')
    sessionStorage.removeItem('user_role')
    setToken('')
    setPassword('')
    setMode('login')
    setLoginRole('user')
    setCurrentRole('user')
    setNeedsSecuritySetup(false)
    setError('')
    setSuccess('')
  }

  function updateSignupQuestion(index, field, value) {
    setSignupQuestions((current) =>
      current.map((item, i) => i === index ? { ...item, [field]: value } : item)
    )
  }

  if (checkingSession) {
    return (
      <div className="auth-loading">
        <div className="auth-spinner" />
        <p>Checking your session...</p>
      </div>
    )
  }

  if (token && needsSecuritySetup) {
    return (
      <main className="auth-page">
        <header className="auth-brand">
          <div className="auth-brand-icon">✉</div>
          <span>SpamShield</span>
          <span className="auth-brand-tag">ACCOUNT SECURITY SETUP</span>
        </header>
        <section className="auth-card">
          <h1>Secure your account.</h1>
          <p className="auth-description">
            This existing account needs three security questions before password recovery can be used.
          </p>
          <SecurityQuestionFields
            options={questionOptions}
            values={signupQuestions}
            onChange={updateSignupQuestion}
          />
          {error && <div className="auth-error" role="alert">{error}</div>}
          <button className="auth-submit" disabled={busy} onClick={saveExistingUserQuestions}>
            {busy ? 'Please wait...' : 'Save security questions →'}
          </button>
          <button className="auth-tab" type="button" onClick={logout}>Log out</button>
        </section>
      </main>
    )
  }

  if (token && currentRole === 'admin') {
    return (
      <>
        <div className="session-bar">
          <div><span className="session-status" />Admin session · <strong>{email}</strong></div>
          <button className="logout-button" onClick={logout}>Log out</button>
        </div>
        <AdminDashboard />
      </>
    )
  }

  if (token) {
    return (
      <>
        <div className="session-bar">
          <div><span className="session-status" />Signed in as <strong>{email}</strong></div>
          <button className="logout-button" onClick={logout}>Log out</button>
        </div>
        <Dashboard />
      </>
    )
  }

  return (
    <main className="auth-page">
      <div className="auth-glow auth-glow-one" />
      <div className="auth-glow auth-glow-two" />
      <header className="auth-brand">
        <div className="auth-brand-icon">✉</div>
        <span>SpamShield</span>
        <span className="auth-brand-tag">SMART MESSAGE SECURITY</span>
      </header>

      <section className="auth-card">
        <div className="auth-icon">{mode === 'login' ? '↗' : '✦'}</div>
        <p className="auth-eyebrow">YOUR PERSONAL SECURITY WORKSPACE</p>

        <h1>
          {mode === 'login' ? (loginRole === 'admin' ? 'Administrator sign in.' : 'Welcome back.')
            : mode === 'signup' ? 'Create your account.'
            : mode === 'forgot' ? 'Recover your account.'
            : mode === 'recovery-answers' ? 'Verify your identity.'
            : 'Create a new password.'}
        </h1>
        <p className="auth-description">
          {mode === 'login' ? (loginRole === 'admin' ? 'Sign in to manage SpamShield users and activity.' : 'Sign in to continue to your SpamShield dashboard.')
            : mode === 'signup' ? 'Join SpamShield to analyze suspicious SMS and emails.'
            : mode === 'forgot' ? 'Enter your registered email to view your security questions.'
            : mode === 'recovery-answers' ? 'Answer the three questions you selected during sign up.'
            : 'Choose a strong password with at least 8 characters.'}
        </p>

        {(mode === 'login' || mode === 'signup') && (
          <div className="auth-role-wrap">
            <label htmlFor="auth-role">Sign in as</label>
            <select
              id="auth-role"
              className="auth-role-select"
              value={loginRole}
              onChange={(event) => {
                const nextRole = event.target.value
                setLoginRole(nextRole)
                if (nextRole === 'admin') setMode('login')
                setError('')
                setSuccess('')
              }}
            >
              <option value="user">User</option>
              <option value="admin">Admin</option>
            </select>
          </div>
        )}

        {(mode === 'login' || (mode === 'signup' && loginRole === 'user')) && (
          <div className="auth-tabs">
            <button type="button" className={mode === 'login' ? 'auth-tab active' : 'auth-tab'}
              onClick={() => { setMode('login'); setError(''); setSuccess('') }}>Login</button>
            {loginRole === 'user' && (
              <button type="button" className={mode === 'signup' ? 'auth-tab active' : 'auth-tab'}
                onClick={() => { setMode('signup'); setError(''); setSuccess('') }}>Sign up</button>
            )}
          </div>
        )}

        {success && <div className="auth-success" role="status">{success}</div>}

        {mode === 'login' && (
          <form onSubmit={handleAuth}>
            <label htmlFor="auth-email">Email address</label>
            <input id="auth-email" type="email" value={email}
              onChange={(event) => setEmail(event.target.value)}
              placeholder="you@example.com" autoComplete="email" maxLength={254} required />
            <label htmlFor="auth-password">Password</label>
            <input id="auth-password" type="password" value={password}
              onChange={(event) => setPassword(event.target.value)}
              placeholder="Your password" autoComplete="current-password"
              minLength={8} maxLength={128} required />
            {error && <div className="auth-error" role="alert">{error}</div>}
            <button className="auth-submit" type="submit" disabled={busy}>
              {busy ? 'Please wait...' : loginRole === 'admin' ? 'Admin login →' : 'Login to dashboard →'}
            </button>
            {loginRole === 'user' ? (
              <button className="auth-tab" type="button" onClick={() => {
                setMode('forgot'); setError(''); setSuccess('')
              }}>Forgot password?</button>
            ) : (
              <p className="auth-hint">Admin accounts are created by the system administrator. Public admin sign-up is disabled.</p>
            )}
          </form>
        )}

        {mode === 'signup' && loginRole === 'user' && (
          <form onSubmit={handleAuth}>
            <label htmlFor="auth-email">Email address</label>
            <input id="auth-email" type="email" value={email}
              onChange={(event) => setEmail(event.target.value)}
              placeholder="you@example.com" autoComplete="email" maxLength={254} required />
            <label htmlFor="auth-password">Password</label>
            <input id="auth-password" type="password" value={password}
              onChange={(event) => setPassword(event.target.value)}
              placeholder="At least 8 characters" autoComplete="new-password"
              minLength={8} maxLength={128} required />
            <p className="auth-hint">Select three different security questions and remember your answers.</p>
            <SecurityQuestionFields options={questionOptions} values={signupQuestions} onChange={updateSignupQuestion} />
            {error && <div className="auth-error" role="alert">{error}</div>}
            <button className="auth-submit" type="submit" disabled={busy}>
              {busy ? 'Please wait...' : 'Create account →'}
            </button>
          </form>
        )}

        {mode === 'forgot' && (
          <form onSubmit={beginRecovery}>
            <label htmlFor="recovery-email">Registered email address</label>
            <input id="recovery-email" type="email" value={email}
              onChange={(event) => setEmail(event.target.value)}
              placeholder="you@example.com" maxLength={254} required />
            {error && <div className="auth-error" role="alert">{error}</div>}
            <button className="auth-submit" type="submit" disabled={busy}>
              {busy ? 'Please wait...' : 'Continue →'}
            </button>
            <button className="auth-tab" type="button" onClick={() => { setMode('login'); setError('') }}>Back to login</button>
          </form>
        )}

        {mode === 'recovery-answers' && (
          <form onSubmit={verifyRecoveryAnswers}>
            {recoveryQuestions.map((question) => (
              <div key={question.id}>
                <label htmlFor={`answer-${question.id}`}>{question.question}</label>
                <input id={`answer-${question.id}`} type="text" autoComplete="off"
                  value={recoveryAnswers[question.id] || ''}
                  onChange={(event) => setRecoveryAnswers((current) => ({
                    ...current, [question.id]: event.target.value,
                  }))}
                  maxLength={100} required />
              </div>
            ))}
            {error && <div className="auth-error" role="alert">{error}</div>}
            <button className="auth-submit" type="submit" disabled={busy}>
              {busy ? 'Verifying...' : 'Verify answers →'}
            </button>
            <button className="auth-tab" type="button" onClick={() => { setMode('forgot'); setError('') }}>Back</button>
          </form>
        )}

        {mode === 'reset-password' && (
          <form onSubmit={saveNewPassword}>
            <label htmlFor="new-password">New password</label>
            <input id="new-password" type="password" value={newPassword}
              onChange={(event) => setNewPassword(event.target.value)}
              placeholder="At least 8 characters" minLength={8} maxLength={128}
              autoComplete="new-password" required />
            {error && <div className="auth-error" role="alert">{error}</div>}
            <button className="auth-submit" type="submit" disabled={busy}>
              {busy ? 'Saving...' : 'Change password →'}
            </button>
          </form>
        )}

        <div className="auth-security-note">
          <span>◇</span>
          <p>Passwords and security answers are hashed on the server. Recovery verification is limited to five attempts.</p>
        </div>
      </section>

      <footer className="auth-footer">
        <span>SpamShield · MCA Minor Project</span>
        <span>React + FastAPI + Machine Learning</span>
      </footer>
    </main>
  )
}

function SecurityQuestionFields({ options, values, onChange }) {
  return (
    <div className="security-question-fields">
      {values.map((item, index) => (
        <div key={index}>
          <label htmlFor={`security-question-${index}`}>Security question {index + 1}</label>
          <select id={`security-question-${index}`} value={item.question_id}
            onChange={(event) => onChange(index, 'question_id', event.target.value)} required>
            <option value="">Choose a question</option>
            {options.map((option) => (
              <option key={option.id} value={option.id}
                disabled={values.some((selected, i) => i !== index && selected.question_id === option.id)}>
                {option.question}
              </option>
            ))}
          </select>
          <label htmlFor={`security-answer-${index}`}>Your answer</label>
          <input id={`security-answer-${index}`} type="text" value={item.answer}
            onChange={(event) => onChange(index, 'answer', event.target.value)}
            placeholder="Enter your answer" minLength={2} maxLength={100}
            autoComplete="off" required />
        </div>
      ))}
    </div>
  )
}

export default App
