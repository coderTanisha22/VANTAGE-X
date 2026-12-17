

import { useState } from 'react';
import Header from './components/Header';
import ImageUpload from './components/ImageUpload';
import ResultsPanel from './components/ResultsPanel';
import DamageDetails from './components/DamageDetails';
import ReportSection from './components/ReportSection';
import { analyzeImage } from './api';

function App() {
  const [imageFile, setImageFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [runVlm, setRunVlm] = useState(true);

  const handleImageSelect = (file) => {
    setImageFile(file);
    setImagePreview(URL.createObjectURL(file));
    setResults(null);
    setError(null);
  };

  const handleAnalyze = async () => {
    if (!imageFile) return;
    setLoading(true);
    setError(null);
    try {
      const data = await analyzeImage(imageFile, confThreshold, runVlm);
      setResults(data);
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Analysis failed. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setImageFile(null);
    setImagePreview(null);
    setResults(null);
    setError(null);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900 text-white">
      <Header />

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pb-16">
        {/* Upload Section */}
        <section className="mb-12">
          <ImageUpload
            onImageSelect={handleImageSelect}
            imagePreview={imagePreview}
            imageFile={imageFile}
            onAnalyze={handleAnalyze}
            loading={loading}
            confThreshold={confThreshold}
            setConfThreshold={setConfThreshold}
            runVlm={runVlm}
            setRunVlm={setRunVlm}
            onReset={handleReset}
          />
        </section>

        {/* Error Display */}
        {error && (
          <div className="mb-8 p-4 bg-red-500/10 border border-red-500/30 rounded-xl text-red-400 text-center">
            <p className="font-medium">{error}</p>
          </div>
        )}

        {/* Results Section */}
        {results && (
          <>
            <section className="mb-12">
              <ResultsPanel results={results} imagePreview={imagePreview} />
            </section>

            <section className="mb-12">
              <DamageDetails results={results} />
            </section>

            <section className="mb-12">
              <ReportSection results={results} />
            </section>
          </>
        )}
      </main>
    </div>
  );
}

export default App;