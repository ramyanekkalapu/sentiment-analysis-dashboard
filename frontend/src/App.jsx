import { useState } from 'react'

const EXAMPLES = [
  'I loved this experience. It was smooth and reliable.',
  'This was disappointing and frustrating to use.',
  'The product quality is excellent and I would recommend it.',
]

export default function App() {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const analyzeSentiment = async () => {
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch('http://localhost:5000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.error || 'Prediction failed')
      }

      setResult(data)
    } catch (err) {
      setError(err.message || 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page">
      <div className="card">
        <p className="eyebrow">Portfolio Project</p>
        <h1>Sentiment Analysis Dashboard</h1>
        <p className="subtitle">
          Analyze user-entered text and predict whether the sentiment is positive or negative.
        </p>

        <label htmlFor="review">Enter text</label>
        <textarea
          id="review"
          rows="7"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Type a product review, customer feedback, or app experience here..."
        />

        <div className="actions">
          <button onClick={analyzeSentiment} disabled={loading || !text.trim()}>
            {loading ? 'Analyzing...' : 'Analyze Sentiment'}
          </button>
        </div>

        <div className="examples">
          <span>Try examples:</span>
          {EXAMPLES.map((example) => (
            <button
              key={example}
              className="chip"
              onClick={() => setText(example)}
              type="button"
            >
              Use sample
            </button>
          ))}
        </div>

        {error && <div className="error">{error}</div>}

        {result && (
          <div className="result">
            <h2>Prediction Result</h2>
            <p>
              <strong>Label:</strong> {result.label}
            </p>
            <p>
              <strong>Confidence:</strong> {(result.confidence * 100).toFixed(2)}%
            </p>
            <p>
              <strong>Positive Probability:</strong> {(result.probabilities.positive * 100).toFixed(2)}%
            </p>
            <p>
              <strong>Negative Probability:</strong> {(result.probabilities.negative * 100).toFixed(2)}%
            </p>
          </div>
        )}
      </div>
    </div>
  )
}
