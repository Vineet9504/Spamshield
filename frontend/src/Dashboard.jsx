import { useState } from 'react'
import API_URL from './api.js'
import './App.css'

const MAX_BATCH_MESSAGES = 100
const MAX_CSV_BYTES = 1024 * 1024
const ATTACK_SAMPLE = 'URGENT: Your bank account will be blocked today. Verify KYC now at https://example.invalid/verify'
const OBFUSCATION_TARGETS = /\b(?:urgent|verify|account|blocked|claim|free|prize|winner|otp|kyc|bank|update|payment|suspended|reward|click)\b/gi

function parseCsvRows(csvText) {
  const rows = []
  let row = []
  let field = ''
  let inQuotes = false

  for (let index = 0; index < csvText.length; index += 1) {
    const character = csvText[index]

    if (character === '"') {
      if (inQuotes && csvText[index + 1] === '"') {
        field += '"'
        index += 1
      } else {
        inQuotes = !inQuotes
      }
    } else if (character === ',' && !inQuotes) {
      row.push(field)
      field = ''
    } else if ((character === '\n' || character === '\r') && !inQuotes) {
      if (character === '\r' && csvText[index + 1] === '\n') index += 1
      row.push(field)
      rows.push(row)
      row = []
      field = ''
    } else {
      field += character
    }
  }

  if (inQuotes) throw new Error('CSV me ek quoted cell ka closing quote missing hai.')
  if (field.length > 0 || row.length > 0) {
    row.push(field)
    rows.push(row)
  }

  return rows
}

function parseMessageCsv(csvText) {
  const rows = parseCsvRows(csvText.replace(/^\uFEFF/, ''))
    .filter((row) => row.some((cell) => cell.trim()))

  if (rows.length === 0) throw new Error('CSV file me koi message nahi mila.')

  const messageHeaders = new Set(['message', 'sms', 'text', 'body', 'content', 'message_text', 'sms_text'])
  const headerColumn = rows[0].findIndex((cell) => messageHeaders.has(cell.trim().toLowerCase()))
  const hasHeader = headerColumn >= 0
  const messageColumn = hasHeader ? headerColumn : 0
  const dataRows = hasHeader ? rows.slice(1) : rows
  const messages = dataRows
    .map((row, index) => ({
      rowNumber: index + (hasHeader ? 2 : 1),
      message: (row[messageColumn] || '').trim(),
    }))
    .filter((item) => item.message)

  if (messages.length === 0) throw new Error('CSV me message column ke neeche koi message nahi mila.')
  if (messages.length > MAX_BATCH_MESSAGES) {
    throw new Error(`Ek batch me adhiktam ${MAX_BATCH_MESSAGES} messages hi process ho sakte hain.`)
  }
  const tooLong = messages.find((item) => item.message.length > 20000)
  if (tooLong) throw new Error(`CSV row ${tooLong.rowNumber} ka message 20,000 characters se lamba hai.`)

  return messages
}

function mutateKeywords(message, transform) {
  let changed = false
  const text = message.replace(OBFUSCATION_TARGETS, (word) => {
    changed = true
    return transform(word)
  })
  return { text, changed }
}

function buildAttackVariants(message) {
  const leetspeak = mutateKeywords(message, (word) => word
    .replace(/e/gi, '3')
    .replace(/a/gi, '4')
    .replace(/i/gi, '1')
    .replace(/o/gi, '0'))
  const spaced = mutateKeywords(message, (word) => [...word].join(' '))
  const punctuation = mutateKeywords(message, (word) => [...word].join('.'))

  return [
    { id: 'original', label: 'Original message', description: 'Unchanged baseline', text: message, changed: true },
    { id: 'leetspeak', label: 'Number substitutions', description: 'Examples: e → 3, a → 4, i → 1, o → 0', ...leetspeak },
    { id: 'spaced', label: 'Inserted spaces', description: 'Splits selected keywords with spaces', ...spaced },
    { id: 'punctuation', label: 'Inserted punctuation', description: 'Adds dots inside selected keywords', ...punctuation },
  ]
}

function escapeCsvCell(value) {
  const text = String(value ?? '')
  return `"${text.replace(/"/g, '""')}"`
}

function App() {
  const [activeTool, setActiveTool] = useState('single')
  const [messageType, setMessageType] = useState('sms')
  const [message, setMessage] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [attackMessage, setAttackMessage] = useState(ATTACK_SAMPLE)
  const [attackResults, setAttackResults] = useState([])
  const [attackLoading, setAttackLoading] = useState(false)
  const [attackError, setAttackError] = useState('')
  const [batchType, setBatchType] = useState('sms')
  const [batchFileName, setBatchFileName] = useState('')
  const [batchRows, setBatchRows] = useState([])
  const [batchResults, setBatchResults] = useState([])
  const [batchProgress, setBatchProgress] = useState(0)
  const [batchLoading, setBatchLoading] = useState(false)
  const [batchError, setBatchError] = useState('')

  async function requestPrediction(text, type) {
    const response = await fetch(`${API_URL}/api/predict`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${sessionStorage.getItem('access_token') || ''}`,
      },
      body: JSON.stringify({ message: text, message_type: type }),
    })
    const data = await response.json().catch(() => ({}))
    if (!response.ok) throw new Error(data.detail || 'The prediction request failed.')
    return data
  }

  async function handleSubmit(event) {
    event.preventDefault()
    setError('')
    setResult(null)

    if (!message.trim()) {
      setError('Please enter a message before checking.')
      return
    }

    setLoading(true)

    try {
      setResult(await requestPrediction(message.trim(), messageType))
    } catch (err) {
      setError(
        err.message?.includes('fetch')
          ? 'Cannot connect to the Python API. Make sure the backend is running on port 8000.'
          : (err.message || 'The prediction request failed.')
      )
    } finally {
      setLoading(false)
    }
  }

  async function runAttackPlayground() {
    const baseMessage = attackMessage.trim()
    setAttackError('')
    setAttackResults([])
    if (!baseMessage) {
      setAttackError('Pehle test message enter karein.')
      return
    }

    const variants = buildAttackVariants(baseMessage)
    setAttackLoading(true)
    try {
      const results = await Promise.all(variants.map(async (variant) => {
        if (!variant.changed) {
          return { ...variant, prediction: '', model: '', error: 'Is text me supported target keywords nahi mile; variant ko API par nahi bheja.' }
        }
        try {
          const data = await requestPrediction(variant.text, 'sms')
          return { ...variant, prediction: data.prediction, model: data.model_used, error: '' }
        } catch (requestError) {
          return { ...variant, prediction: '', model: '', error: requestError.message || 'Prediction request failed.' }
        }
      }))
      setAttackResults(results)
    } finally {
      setAttackLoading(false)
    }
  }

  async function handleBatchFileChange(event) {
    const file = event.target.files?.[0]
    setBatchError('')
    setBatchRows([])
    setBatchResults([])
    setBatchProgress(0)
    setBatchFileName('')
    if (!file) return
    if (file.size > MAX_CSV_BYTES) {
      setBatchError('CSV file 1 MB se chhoti honi chahiye.')
      event.target.value = ''
      return
    }

    try {
      const messages = parseMessageCsv(await file.text())
      setBatchRows(messages)
      setBatchFileName(file.name)
    } catch (parseError) {
      setBatchError(parseError.message || 'CSV file ko read nahi kar paaye.')
      event.target.value = ''
    }
  }

  async function runBatchScan() {
    if (batchRows.length === 0) {
      setBatchError('Pehle valid CSV file select karein.')
      return
    }

    setBatchError('')
    setBatchResults([])
    setBatchProgress(0)
    setBatchLoading(true)
    const completed = new Array(batchRows.length)
    let nextIndex = 0
    let completedCount = 0

    async function worker() {
      while (nextIndex < batchRows.length) {
        const index = nextIndex
        nextIndex += 1
        const item = batchRows[index]
        try {
          const data = await requestPrediction(item.message, batchType)
          completed[index] = {
            ...item,
            prediction: data.prediction,
            model: data.model_used,
            error: '',
          }
        } catch (requestError) {
          completed[index] = {
            ...item,
            prediction: '',
            model: '',
            error: requestError.message || 'Prediction request failed.',
          }
        }
        completedCount += 1
        setBatchProgress(completedCount)
      }
    }

    try {
      await Promise.all(Array.from({ length: Math.min(3, batchRows.length) }, () => worker()))
      setBatchResults(completed)
    } finally {
      setBatchLoading(false)
    }
  }

  function downloadBatchResults() {
    const rows = [
      ['CSV row', 'Message', 'Prediction', 'Model', 'Error'],
      ...batchResults.map((item) => [item.rowNumber, item.message, item.prediction, item.model, item.error]),
    ]
    const csv = `\uFEFF${rows.map((row) => row.map(escapeCsvCell).join(',')).join('\r\n')}`
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = 'spamshield-batch-results.csv'
    link.click()
    URL.revokeObjectURL(url)
  }

  function downloadSampleCsv() {
    const sample = '\uFEFFmessage\r\n"Your package delivery is scheduled for today."\r\n"URGENT: Verify your account at https://example.invalid/claim"\r\n'
    const url = URL.createObjectURL(new Blob([sample], { type: 'text/csv;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = 'spamshield-sample-messages.csv'
    link.click()
    URL.revokeObjectURL(url)
  }

  function handleClear() {
    setMessage('')
    setResult(null)
    setError('')
  }

  const prediction = result?.prediction?.toUpperCase() || ''
  const isSafe = prediction.includes('NOT SPAM') || prediction.startsWith('HAM')
  const isReviewRequired = prediction.includes('REVIEW REQUIRED')
  const isPhishing = prediction.includes('PHISHING')

  const resultClass = isSafe
    ? 'result-safe'
    : isReviewRequired
      ? 'result-review'
      : isPhishing
        ? 'result-warning'
        : 'result-danger'

  function getGeneralScoreLabel(label) {
    const key = String(label).toLowerCase()

    if (result?.model_used === 'Email Model') {
      return {
        0: 'Normal email',
        1: 'Phishing',
        2: 'Spam email',
      }[key] || label
    }

    return {
      ham: 'Not Spam',
      spam: 'Spam',
    }[key] || label
  }

  function getSmishingScoreLabel(label) {
    return ({
      0: 'Not labelled smishing',
      1: 'Labelled smishing',
    }[String(label)] || `Label ${label}`)
  }

  function getTransactionSignalLabel(signal) {
    const value = String(signal).toLowerCase()
    if (value.includes('credited')) return 'Credit transaction wording'
    if (value.includes('debited')) return 'Debit transaction wording'
    if (value.includes('account balance')) return 'Account balance wording'
    if (value.includes('account ending')) return 'Account reference wording'
    if (value.includes('transfer to')) return 'Transfer wording'
    if (value.includes('withdrawal')) return 'Withdrawal wording'
    if (value.includes('yono')) return 'YONO reference'
    if (value.includes('upi')) return 'UPI reference'
    if (value.includes('neft')) return 'NEFT reference'
    if (value.includes('imps')) return 'IMPS reference'
    if (value.includes('avlbal')) return 'Available balance abbreviation'
    if (value.includes('a/c')) return 'Account abbreviation'
    if (value.includes('transaction')) return 'Transaction wording'
    if (value.includes('atm')) return 'ATM transfer wording'
    return String(signal).replace(/\\b/g, '').replace(/\\/g, '')
  }

  function renderScoreRows(scoreObject, labelFunction) {
    if (!scoreObject || Object.keys(scoreObject).length === 0) {
      return <p className="ss-muted">Scores are not available for this model.</p>
    }

    return Object.entries(scoreObject).map(([label, score]) => {
      const numericScore = Number(score)
      const safeScore = Number.isFinite(numericScore)
        ? Math.max(0, Math.min(100, numericScore))
        : 0

      return (
        <div className="score-row" key={label}>
          <div className="score-label">
            <span>{labelFunction(label)}</span>
            <strong>{safeScore.toFixed(2)}%</strong>
          </div>
          <div className="score-track">
            <div className="score-fill" style={{ width: `${safeScore}%` }} />
          </div>
        </div>
      )
    })
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="SpamShield home">
          <span className="brand-icon">✉</span>
          <span>SpamShield</span>
        </a>
        <span className="project-tag">MCA ML PROJECT</span>
      </header>

      <main className="main-content">
        <section className="hero">
          <div className="eyebrow">
            <span className="status-dot" />
            MACHINE LEARNING POWERED
          </div>
          <h1>
            Spot the <span className="gradient-text">suspicious.</span>
          </h1>
          <p>Check SMS messages and emails with your trained machine learning models.</p>
        </section>
        
        <nav className="tool-tabs" aria-label="Analysis tools">
          <button type="button" className={activeTool === 'single' ? 'tool-tab active' : 'tool-tab'} onClick={() => setActiveTool('single')}>
            <span>01</span> Single check
          </button>
          <button type="button" className={activeTool === 'playground' ? 'tool-tab active' : 'tool-tab'} onClick={() => setActiveTool('playground')}>
            <span>02</span> Attack Playground
          </button>
          <button type="button" className={activeTool === 'bulk' ? 'tool-tab active' : 'tool-tab'} onClick={() => setActiveTool('bulk')}>
            <span>03</span> Bulk CSV scan
          </button>
        </nav>

        {activeTool === 'single' && <section className="workspace">
          <form className="analyzer-card" onSubmit={handleSubmit}>
            <div className="section-heading">
              <div>
                <span className="step-label">MESSAGE ANALYZER</span>
                <h2>What would you like to check?</h2>
              </div>
              <span className="shield-icon">⬡</span>
            </div>

            <div className="field-label">Message type</div>
            <div className="type-selector">
              <button
                type="button"
                className={messageType === 'sms' ? 'type-option active' : 'type-option'}
                onClick={() => {
                  setMessageType('sms')
                  setResult(null)
                  setError('')
                }}
              >
                <span>▣</span> SMS
              </button>
              <button
                type="button"
                className={messageType === 'email' ? 'type-option active' : 'type-option'}
                onClick={() => {
                  setMessageType('email')
                  setResult(null)
                  setError('')
                }}
              >
                <span>✉</span> Email
              </button>
            </div>

            <label className="field-label" htmlFor="message">Your message</label>
            <textarea
              id="message"
              className="message-input"
              value={message}
              onChange={(event) => setMessage(event.target.value)}
              placeholder={messageType === 'sms' ? 'Paste an SMS here...' : 'Paste the email subject and body here...'}
              maxLength={20000}
              rows={7}
            />

            <div className="input-footer">
              <span>Do not include real passwords, PINs or OTPs.</span>
              <span>{message.length.toLocaleString()} / 20,000</span>
            </div>

            <div className="ss-action-row">
              <button className="analyze-button" type="submit" disabled={loading}>
                {loading ? (
                  <><span className="spinner" /> Analyzing message...</>
                ) : (
                  <>Analyze message <span>→</span></>
                )}
              </button>
              <button className="ss-reset-button" type="button" onClick={handleClear} disabled={loading}>
                <span aria-hidden="true">↺</span> Clear / Reset
              </button>
            </div>

            {error && (
              <div className="error-box" role="alert">
                <strong>Something went wrong</strong>
                <p>{error}</p>
              </div>
            )}
          </form>

          <aside className="side-panel">
            <div className="side-icon">✦</div>
            <h3>How it works</h3>
            <div className="info-step">
              <span>01</span>
              <div>
                <strong>Choose message type</strong>
                <p>Select SMS or Email. SpamShield automatically uses the appropriate model.</p>
              </div>
            </div>
            <div className="info-step">
              <span>02</span>
              <div>
                <strong>Analyze the text</strong>
                <p>The models check message patterns and return a classification with supporting signals.</p>
              </div>
            </div>
            <div className="info-step">
              <span>03</span>
              <div>
                <strong>Understand the result</strong>
                <p>Review model scores, detected indicators and the explanation below the result.</p>
              </div>
            </div>
            <div className="privacy-note">
              <span>ⓘ</span>
              <p>This is a student project. Predictions are estimates, not proof that a message is safe or fraudulent.</p>
            </div>
          </aside>
        </section>}

        {activeTool === 'playground' && (
          <section className="tool-panel">
            <div className="tool-panel-header">
              <div>
                <span className="step-label">ROBUSTNESS LAB</span>
                <h2>Spam Attack Playground</h2>
                <p>Ek synthetic SMS ko common text obfuscations ke saath model par chala kar predictions compare karein.</p>
              </div>
              <span className="tool-panel-icon" aria-hidden="true">⚡</span>
            </div>

            <label className="field-label" htmlFor="attack-message">Test SMS</label>
            <textarea
              id="attack-message"
              className="message-input tool-textarea"
              value={attackMessage}
              onChange={(event) => setAttackMessage(event.target.value)}
              maxLength={20000}
              rows={4}
              placeholder="Synthetic ya anonymized SMS paste karein..."
            />

            <div className="input-footer">
              <span>Default message synthetic hai aur example.invalid link use karta hai.</span>
              <span>{attackMessage.length.toLocaleString()} / 20,000</span>
            </div>

            <div className="tool-actions">
              <button className="analyze-button tool-primary" type="button" onClick={runAttackPlayground} disabled={attackLoading}>
                {attackLoading ? <><span className="spinner" /> Comparing variants...</> : <>Generate variants &amp; analyze <span>→</span></>}
              </button>
              <button className="ss-reset-button" type="button" onClick={() => {
                setAttackMessage(ATTACK_SAMPLE)
                setAttackResults([])
                setAttackError('')
              }} disabled={attackLoading}>
                Reset sample
              </button>
            </div>

            {attackError && <div className="error-box" role="alert"><strong>Could not run comparison</strong><p>{attackError}</p></div>}
            
            <div className="tool-info-note">
              Predictions are returned by the same SMS API as the main analyzer. This is a robustness demonstration, not an accuracy benchmark.
            </div>

            {attackResults.length > 0 && (
              <div className="table-wrap attack-results">
                <table className="results-table">
                  <thead><tr><th>Variant</th><th>Message sent to model</th><th>Prediction</th></tr></thead>
                  <tbody>
                    {attackResults.map((item) => {
                      const label = String(item.prediction || '').toUpperCase()
                      const safe = label.includes('NOT SPAM') || label.startsWith('HAM')
                      return (
                        <tr key={item.id}>
                          <td><strong>{item.label}</strong><small>{item.description}</small></td>
                          <td><code className="variant-message">{item.text}</code>{item.error && <small className="table-error">{item.error}</small>}</td>
                          <td>{item.prediction ? <span className={`classification-pill ${safe ? 'pill-safe' : 'pill-spam'}`}>{item.prediction}</span> : <span className="classification-pill pill-neutral">Not run</span>}{item.model && <small>{item.model}</small>}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}

        {activeTool === 'bulk' && (
          <section className="tool-panel">
            <div className="tool-panel-header">
              <div>
                <span className="step-label">BATCH ANALYSIS</span>
                <h2>Scan messages from CSV</h2>
                <p>CSV ke har message ko wahi SMS/Email prediction API check karegi. Results ko CSV me export kar sakte hain.</p>
              </div>
              <span className="tool-panel-icon" aria-hidden="true">▤</span>
            </div>

            <div className="batch-controls">
              <div>
                <label className="field-label" htmlFor="batch-type">Message type</label>
                <select id="batch-type" className="model-select" value={batchType} onChange={(event) => setBatchType(event.target.value)} disabled={batchLoading}>
                  <option value="sms">SMS</option>
                  <option value="email">Email</option>
                </select>
              </div>
              <div>
                <label className="field-label" htmlFor="batch-file">CSV file</label>
                <input id="batch-file" className="file-input" type="file" accept=".csv,text/csv" onChange={handleBatchFileChange} disabled={batchLoading} />
              </div>
            </div>

            <div className="batch-guidance">
              <p>CSV me <code>message</code> naam ka column rakhein; header na ho to pehla column message maana jayega.</p>
              <button type="button" className="text-button" onClick={downloadSampleCsv}>Download sample CSV</button>
            </div>
            <div className="tool-info-note">
              Limit: {MAX_BATCH_MESSAGES} messages, 1 MB file, 20,000 characters per message. Messages prediction ke liye backend ko bheje jaate hain; sensitive data wali files upload na karein.
            </div>

            {batchFileName && <div className="file-summary"><strong>{batchFileName}</strong><span>{batchRows.length} messages ready</span></div>}

            <div className="tool-actions">
              <button className="analyze-button tool-primary" type="button" onClick={runBatchScan} disabled={batchLoading || batchRows.length === 0}>
                {batchLoading ? <><span className="spinner" /> Scanning {batchProgress} / {batchRows.length}...</> : <>Analyze CSV messages <span>→</span></>}
              </button>
              <button className="ss-reset-button" type="button" onClick={() => {
                setBatchFileName('')
                setBatchRows([])
                setBatchResults([])
                setBatchProgress(0)
                setBatchError('')
                const input = document.getElementById('batch-file')
                if (input) input.value = ''
              }} disabled={batchLoading}>
                Clear file
              </button>
            </div>

            {batchError && <div className="error-box" role="alert"><strong>CSV issue</strong><p>{batchError}</p></div>}

            {batchResults.length > 0 && (
              <>
                <div className="batch-summary">
                  <div><strong>{batchResults.length}</strong><span>Processed</span></div>
                  <div><strong>{batchResults.filter((item) => !item.error && !String(item.prediction).toUpperCase().includes('NOT SPAM') && !String(item.prediction).toUpperCase().startsWith('HAM')).length}</strong><span>Spam / phishing labels</span></div>
                  <div><strong>{batchResults.filter((item) => item.error).length}</strong><span>Request errors</span></div>
                  <button type="button" className="text-button" onClick={downloadBatchResults}>Export results CSV</button>
                </div>
                <div className="table-wrap">
                  <table className="results-table">
                    <thead><tr><th>CSV row</th><th>Message</th><th>Prediction</th></tr></thead>
                    <tbody>
                      {batchResults.map((item) => {
                        const label = String(item.prediction || '').toUpperCase()
                        const safe = label.includes('NOT SPAM') || label.startsWith('HAM')
                        return (
                          <tr key={`${item.rowNumber}-${item.message.slice(0, 18)}`}>
                            <td>{item.rowNumber}</td>
                            <td className="batch-message-cell">{item.message}{item.error && <small className="table-error">{item.error}</small>}</td>
                            <td>{item.prediction ? <span className={`classification-pill ${safe ? 'pill-safe' : 'pill-spam'}`}>{item.prediction}</span> : <span className="classification-pill pill-neutral">Error</span>}{item.model && <small>{item.model}</small>}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </section>
        )}
        

        {activeTool === 'single' && result && (
          <section className="prediction-card" aria-live="polite">
            <div className="prediction-header">
              <div>
                <span className="step-label">ANALYSIS COMPLETE</span>
                <h2>Prediction result</h2>
              </div>
              <span className="model-badge">{result.model_used}</span>
            </div>

            <div className={`prediction-banner ${resultClass}`}>
              <span className="prediction-symbol">
                {isSafe ? '✓' : isReviewRequired ? '!' : isPhishing ? '!' : '⚑'}
              </span>
              <div>
                <span className="prediction-label">
                  {isReviewRequired ? 'SAFETY REVIEW STATUS' : 'FINAL CLASSIFICATION'}
                </span>
                <h3>{result.prediction}</h3>
                {result.model_prediction && result.model_prediction.toUpperCase() !== prediction && (
                  <p className="underlying-prediction">
                    General model prediction: {result.model_prediction}
                    Text-model result before context checks: {result.model_prediction}
                  </p>
                )}
              </div>
            </div>

            <section className="ss-explain-card">
              <div className="ss-explain-heading">
                <span className="ss-explain-icon" aria-hidden="true">ⓘ</span>
                <div>
                  <h3>Why this result?</h3>
                  <p>Model signals and text patterns that contributed to this decision.</p>
                </div>
              </div>

              <div className="ss-explain-block">
                <h4>1. General classifier</h4>
                <p className="ss-muted">
                  This model checks whether the message resembles examples labelled spam or ham in its training data.
                </p>
                {renderScoreRows(result.scores, getGeneralScoreLabel)}
              </div>

              {result.smishing_scores && Object.keys(result.smishing_scores).length > 0 && (
                <div className="ss-explain-block">
                  <h4>2. Smishing-risk signal</h4>
                  <p className="ss-muted">
                    This model was trained on smishing labels. Its scores are model outputs, not verified fraud probabilities.
                  </p>
                  {renderScoreRows(result.smishing_scores, getSmishingScoreLabel)}
                </div>
              )}

              <div className="ss-explain-block">
                <h4>3. Detected text indicators</h4>
                <p className="ss-muted">
                  These are text-pattern matches, not proof that the sender is genuine or fraudulent.
                </p>

                <div className="ss-signal-group">
                  <strong>Transaction-related indicators</strong>
                  {Array.isArray(result.transaction_signals) && result.transaction_signals.length > 0 ? (
                    <div className="ss-chip-list">
                      {result.transaction_signals.map((signal, index) => (
                        <span className="ss-chip" key={`${signal}-${index}`}>{getTransactionSignalLabel(signal)}</span>
                      ))}
                    </div>
                  ) : (
                    <p className="ss-muted">No configured transaction indicators detected.</p>
                  )}
                </div>

                <div className="ss-signal-group">
                  <strong>Risk indicators</strong>
                  {Array.isArray(result.risk_signals) && result.risk_signals.length > 0 ? (
                    <div className="ss-chip-list">
                      {result.risk_signals.map((signal, index) => (
                        <span className="ss-chip ss-chip-risk" key={`${signal}-${index}`}>{signal}</span>
                      ))}
                    </div>
                  ) : (
                    <p className="ss-muted">No configured risk patterns detected. This does not guarantee safety.</p>
                  )}
                </div>
              </div>

              {result.note && (
                <div className="ss-explanation-note">
                  <strong>Decision explanation</strong>
                  <p>{result.note}</p>
                </div>
              )}
            </section>

            <p className="result-note">
              Scores show how the models scored this text; they are not calibrated guarantees of fraud or safety.
            </p>
          </section>
        )}
      </main>

      <footer className="app-footer">
        <span>SpamShield · MCA Minor Project</span>
        <span>React · FastAPI · Machine Learning</span>
      </footer>
    </div>
  )
}

export default App
