'use client'

import { useEffect, useMemo, useState } from 'react'
import {
  ArrowDownToLine,
  ArrowUpRight,
  BookOpen,
  BrainCircuit,
  Check,
  ChevronDown,
  Clipboard,
  Clock3,
  FileCode2,
  FolderDown,
  HardDriveDownload,
  ListChecks,
  Search,
  Sparkles,
  X,
} from 'lucide-react'
import practicalConfig from '@/lib/practicals.json'

type Dataset = {
  name: string
  description: string
  downloadUrl: string
  sourceUrl?: string
  includedInZip: boolean
}

type Practical = {
  id: string
  title: string
  topic: string
  category: string
  description: string
  sourceFile: string | null
  code: string
  available: boolean
  dependencies: string[]
  datasets: Dataset[]
  automaticDownloads: string[]
  additionalRequirements: string[]
  steps: string[]
  gpu: string
  timeEstimate: string
}

const practicals = practicalConfig.practicals satisfies Practical[]
const filters = ['All practicals', ...new Set(practicals.map((practical) => practical.category))]
const requirementsHref = '/requirements/requirements.txt'
const globalInstallCommand = `python -m pip install -r requirements.txt`

async function copyToClipboard(text: string) {
  if (!navigator.clipboard?.writeText) {
    throw new Error('Clipboard access is unavailable in this browser context.')
  }
  await navigator.clipboard.writeText(text)
}

export function PracticalLibrary() {
  const [query, setQuery] = useState('')
  const [activeFilter, setActiveFilter] = useState('All practicals')
  const [selectedRequirements, setSelectedRequirements] = useState<Practical | null>(null)
  const [activeDownload, setActiveDownload] = useState<string | null>(null)
  const [copied, setCopied] = useState<string | null>(null)
  const [copyError, setCopyError] = useState<string | null>(null)
  const visiblePracticals = useMemo(() => practicals.filter((practical) => {
    const matchesFilter = activeFilter === 'All practicals' || practical.category === activeFilter
    const searchableText = [
      practical.id,
      practical.title,
      practical.topic,
      practical.category,
      practical.description,
      ...practical.datasets.map((dataset) => `${dataset.name} ${dataset.description}`),
    ].join(' ').toLowerCase()
    const matchesQuery = searchableText.includes(query.toLowerCase())
    return matchesFilter && matchesQuery
  }), [activeFilter, query])

  useEffect(() => {
    if (!selectedRequirements) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setSelectedRequirements(null)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [selectedRequirements])

  useEffect(() => {
    if (!activeDownload) return
    const onPointerDown = (event: PointerEvent) => {
      if (event.target instanceof Element && !event.target.closest('.download-menu-wrap')) {
        setActiveDownload(null)
      }
    }
    document.addEventListener('pointerdown', onPointerDown)
    return () => document.removeEventListener('pointerdown', onPointerDown)
  }, [activeDownload])

  async function handleCopy(key: string, value: string) {
    setCopyError(null)
    setCopied(null)
    try {
      await copyToClipboard(value)
      setCopied(key)
      window.setTimeout(() => setCopied((current) => current === key ? null : current), 1800)
    } catch (error) {
      setCopyError(error instanceof Error ? error.message : 'Could not copy the command.')
    }
  }

  return (
    <main className="min-h-screen bg-background text-foreground">
      <header className="site-header">
        <a className="brand" href="#top" aria-label="Applied Intelligence Lab home">
          <span className="brand-mark"><BrainCircuit aria-hidden="true" /></span>
          <span className="brand-copy"><strong>Applied Intelligence</strong><span>STUDENT RESOURCE LIBRARY</span></span>
        </a>
        <nav className="top-nav" aria-label="Main navigation">
          <a className="nav-current" href="#practicals">Practicals</a>
          <a href="#about">About the lab</a>
        </nav>
        <a className="source-link" href="/Codes.txt" download>
          <FolderDown aria-hidden="true" /> <span>Source bundle</span> <ArrowUpRight aria-hidden="true" />
        </a>
      </header>

      <section className="hero" id="top">
        <div className="hero-copy">
          <div className="eyebrow"><span className="live-dot" /> ADVANCED ARTIFICIAL INTELLIGENCE <span className="eyebrow-divider">/</span> PRACTICALS
          </div>
          <h1>Learn by building.<br /><span>Keep every file.</span></h1>
          <p className="hero-description">A working library of practicals, code and datasets from the Applied Intelligence course. Find a lab, download its source and start experimenting.</p>
          <a className="hero-cta" href="#practicals">Explore practicals <ArrowDownToLine aria-hidden="true" /></a>
        </div>
        <div className="hero-art" aria-label="Course library overview">
          <div className="art-topline"><span>LAB / OVERVIEW</span><span>AI / PRACTICALS</span></div>
          <div className="art-orbit orbit-one" /><div className="art-orbit orbit-two" />
          <div className="art-core"><BrainCircuit aria-hidden="true" /></div>
          <div className="art-label label-one"><span className="art-label-dot" /> NEURAL NETWORKS</div>
          <div className="art-label label-two"><span className="art-label-dot" /> MODEL LAB</div>
          <div className="art-index"><span>13</span><span>PRACTICAL FILES</span></div>
          <div className="art-bottomline"><span>BUILD / TRAIN / EVALUATE</span><Sparkles aria-hidden="true" /></div>
        </div>
      </section>

      <section className="metrics-strip" aria-label="Library summary">
        <div className="metric"><span className="metric-number">13</span><span>source files</span></div>
        <div className="metric"><span className="metric-number">{filters.length - 1}</span><span>practical categories</span></div>
        <div className="metric"><span className="metric-number metric-live"><Check aria-hidden="true" /> Ready</span><span>downloads available</span></div>
        <div className="metrics-note"><BookOpen aria-hidden="true" /><span>Course materials, organized for your next experiment.</span></div>
      </section>

      <section className="library-section" id="practicals">
        <div className="section-heading">
          <div><div className="section-kicker">THE COLLECTION <span>— 13 SOURCE FILES</span></div><h2>Practical library</h2></div>
          <label className="search-box">
            <Search aria-hidden="true" />
            <span className="sr-only">Search practicals</span>
            <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search practicals..." />
          </label>
        </div>

        <div className="filter-row" aria-label="Filter practicals">
          {filters.map((filter) => <button key={filter} className={`filter-pill${activeFilter === filter ? ' selected' : ''}`} type="button" onClick={() => setActiveFilter(filter)} aria-pressed={activeFilter === filter}>{filter}</button>)}
          <button className="sort-label" type="button" onClick={() => { setActiveFilter('All practicals'); setQuery('') }}>Reset <ChevronDown aria-hidden="true" /></button>
        </div>

        <div className="list-header" aria-hidden="true"><span>PRACTICAL / TOPIC</span><span>FORMAT</span><span>FILES</span></div>
        <div className="practical-list" aria-live="polite">
          {visiblePracticals.map((practical) => (
            <article className="practical-row" key={practical.id}>
              <div className="practical-main">
                <span className="practical-id">{practical.id}</span>
                <div className="file-icon"><FileCode2 aria-hidden="true" /></div>
                <div className="practical-copy"><h3>{practical.title}</h3><p>{practical.description}</p></div>
              </div>
              <div className="file-meta"><span className="topic-tag">{practical.topic}</span><span className="file-type">{practical.available ? 'PY · TXT · ZIP' : 'SOURCE MISSING'}</span></div>
              <div className="row-actions">
                <div className="download-menu-wrap">
                  <button
                    className="download-action"
                    type="button"
                    onClick={() => practical.available && setActiveDownload(activeDownload === practical.id ? null : practical.id)}
                    aria-label={practical.available ? `Download ${practical.title}` : `Code unavailable for ${practical.title}`}
                    aria-expanded={activeDownload === practical.id}
                    disabled={!practical.available}
                  >
                    <span>{practical.available ? 'Download' : 'Unavailable'}</span><ArrowDownToLine aria-hidden="true" />
                  </button>
                  {activeDownload === practical.id && practical.sourceFile && (
                    <div className="download-options" role="group" aria-label={`Download options for Practical ${practical.id}`}>
                      <a href={`/practicals/${practical.sourceFile}`} download={practical.sourceFile}><FileCode2 aria-hidden="true" /><span>Python Code <small>.py</small></span></a>
                      <a href={`/practicals/${practical.code}.txt`} download={`${practical.code}.txt`}><FileCode2 aria-hidden="true" /><span>Text Code <small>.txt</small></span></a>
                      <a href={`/downloads/${practical.code}.zip`} download={`${practical.code}.zip`}><FolderDown aria-hidden="true" /><span>Complete Practical <small>.zip</small></span></a>
                    </div>
                  )}
                </div>
                <button className="requirements-action" type="button" onClick={() => { setActiveDownload(null); setSelectedRequirements(practical) }} aria-label={`Requirements for Practical ${practical.id}`}>
                  <span>Requirements</span><ListChecks aria-hidden="true" />
                </button>
              </div>
            </article>
          ))}
          {visiblePracticals.length === 0 && <div className="empty-state"><Search aria-hidden="true" /><p>No practicals match that search.</p><button type="button" onClick={() => { setQuery(''); setActiveFilter('All practicals') }}>Clear filters</button></div>}
        </div>
      </section>

      <section className="about-band" id="about"><div className="about-icon"><Sparkles aria-hidden="true" /></div><div><span className="section-kicker">A NOTE FOR STUDENTS</span><h2>Your lab, ready when you are.</h2><p>Each practical download includes portable source code. Dataset links, install commands and step-by-step run instructions are available from Requirements.</p></div><a href="/Codes.txt" download>Get full source <ArrowDownToLine aria-hidden="true" /></a></section>
      <section className="global-requirements" aria-labelledby="global-requirements-title">
        <div>
          <span className="section-kicker">ONE-TIME SETUP</span>
          <h2 id="global-requirements-title">Global Python requirements</h2>
          <p>Install the verified third-party libraries used across the available practicals.</p>
        </div>
        <div className="global-command">
          <code>{globalInstallCommand}</code>
          <button type="button" onClick={() => void handleCopy('global', globalInstallCommand)} aria-label="Copy global installation command">
            {copied === 'global' ? <Check aria-hidden="true" /> : <Clipboard aria-hidden="true" />}
            {copied === 'global' ? 'Copied' : 'Copy'}
          </button>
          <a href={requirementsHref} download="requirements.txt">Download requirements.txt <ArrowDownToLine aria-hidden="true" /></a>
          {copyError && <span className="copy-error" role="status">{copyError}</span>}
        </div>
      </section>
      <footer className="site-footer"><a className="footer-brand" href="#top">APPLIED INTELLIGENCE <span>·</span> PRACTICAL RESOURCE LIBRARY</a><span>Built for curious minds.</span></footer>

      {selectedRequirements && (
        <div className="requirements-overlay" onMouseDown={(event) => { if (event.target === event.currentTarget) setSelectedRequirements(null) }}>
          <section className="requirements-modal" role="dialog" aria-modal="true" aria-labelledby="requirements-title">
            <header className="requirements-modal-header">
              <div><span className="section-kicker">PRACTICAL {selectedRequirements.id}</span><h2 id="requirements-title">{selectedRequirements.title}</h2></div>
              <button className="modal-close" type="button" onClick={() => setSelectedRequirements(null)} aria-label="Close requirements"><X aria-hidden="true" /></button>
            </header>

            {!selectedRequirements.available && <div className="missing-source-note" role="status">No matching Python source file was found. Code and dependencies are not available for this practical.</div>}

            <section className="requirements-block">
              <h3>Python libraries</h3>
              {selectedRequirements.dependencies.length > 0 ? (
                <>
                  <div className="dependency-tags">{selectedRequirements.dependencies.map((dependency) => <code key={dependency}>{dependency}</code>)}</div>
                  <div className="install-command"><code>python -m pip install {selectedRequirements.dependencies.map((dependency) => dependency.includes('[') ? `"${dependency}"` : dependency).join(' ')}</code>
                    <button type="button" onClick={() => void handleCopy(`practical-${selectedRequirements.id}`, `python -m pip install ${selectedRequirements.dependencies.map((dependency) => dependency.includes('[') ? `"${dependency}"` : dependency).join(' ')}`)}>
                      {copied === `practical-${selectedRequirements.id}` ? <Check aria-hidden="true" /> : <Clipboard aria-hidden="true" />}
                      {copied === `practical-${selectedRequirements.id}` ? 'Copied' : 'Copy command'}
                    </button>
                  </div>
                </>
              ) : <p>Dependencies could not be verified because the source file is missing.</p>}
              {copyError && <p className="copy-error" role="status">{copyError}</p>}
            </section>

            <section className="requirements-block">
              <h3>Datasets</h3>
              {selectedRequirements.datasets.length === 0 ? <p className="built-in-note">No manual dataset download required.</p> : selectedRequirements.datasets.map((dataset) => (
                <div className="dataset-card" key={dataset.name}>
                  <div><strong>{dataset.name}</strong><p>{dataset.description}</p></div>
                  <a href={dataset.downloadUrl} download={dataset.downloadUrl.startsWith('/datasets/') ? dataset.name : undefined} target={dataset.downloadUrl.startsWith('http') ? '_blank' : undefined} rel={dataset.downloadUrl.startsWith('http') ? 'noreferrer' : undefined}><HardDriveDownload aria-hidden="true" /> Download</a>
                  {dataset.sourceUrl && <a className="dataset-source-link" href={dataset.sourceUrl} target="_blank" rel="noreferrer">Official source <ArrowUpRight aria-hidden="true" /></a>}
                </div>
              ))}
            </section>

            {selectedRequirements.automaticDownloads.length > 0 && <section className="requirements-block"><h3>Automatic downloads</h3><ul>{selectedRequirements.automaticDownloads.map((item) => <li key={item}>{item}</li>)}</ul></section>}
            {selectedRequirements.additionalRequirements.length > 0 && <section className="requirements-block"><h3>Additional software / notes</h3><ul>{selectedRequirements.additionalRequirements.map((item) => <li key={item}>{item}</li>)}</ul></section>}
            <section className="requirements-block"><h3>Run the practical</h3><ol>{selectedRequirements.steps.map((step) => <li key={step}>{step}</li>)}</ol></section>
            {selectedRequirements.gpu && <section className="requirements-block"><h3>GPU</h3><p>{selectedRequirements.gpu}</p></section>}
            <section className="requirements-block estimate-note"><h3><Clock3 aria-hidden="true" /> Estimated execution time</h3><p>{selectedRequirements.timeEstimate}</p></section>

            {selectedRequirements.id === '9' && <section className="requirements-block cloud-note"><h3>Practical 9 deployment paths</h3><p><strong>Local FastAPI:</strong> run the script, then test the generated service at <code>http://127.0.0.1:8000/docs</code>.</p><p><strong>Docker Desktop:</strong> use the generated iris_app directory to build and run the container. Docker Desktop is only needed for these container steps.</p><p><strong>Optional Google Cloud Run:</strong> deploy with the gcloud command above only if desired. A cloud project and billing may be required; cloud services can incur charges.</p></section>}
          </section>
        </div>
      )}
    </main>
  )
}
