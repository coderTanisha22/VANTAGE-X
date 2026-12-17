import { useCallback, useRef, useState } from 'react';
import { FiUpload, FiImage, FiX, FiZap } from 'react-icons/fi';

export default function ImageUpload({
  onImageSelect,
  imagePreview,
  imageFile,
  onAnalyze,
  loading,
  confThreshold,
  setConfThreshold,
  runVlm,
  setRunVlm,
  onReset,
}) {
  const fileInputRef = useRef(null);
  const [dragActive, setDragActive] = useState(false);

  const handleDrag = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      onImageSelect(e.dataTransfer.files[0]);
    }
  }, [onImageSelect]);

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      onImageSelect(e.target.files[0]);
    }
  };

  const formatFileSize = (bytes) => {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  };

  return (
    <div className="bg-slate-800/50 backdrop-blur-sm border border-white/10 rounded-2xl p-6 sm:p-8">
      <h2 className="text-lg font-semibold text-white mb-6 flex items-center gap-2">
        <FiUpload className="text-cyan-400" />
        Upload Vehicle Image
      </h2>

      {!imagePreview ? (
        /* Drop Zone */
        <div
          className={`relative border-2 border-dashed rounded-xl p-12 text-center cursor-pointer transition-all duration-300 ${
            dragActive
              ? 'border-cyan-400 bg-cyan-400/5'
              : 'border-slate-600 hover:border-cyan-500/50 hover:bg-slate-700/30'
          }`}
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleFileChange}
            className="hidden"
          />
          <div className="flex flex-col items-center gap-4">
            <div className="p-4 bg-slate-700/50 rounded-full">
              <FiImage className="w-10 h-10 text-slate-400" />
            </div>
            <div>
              <p className="text-white font-medium mb-1">
                Drag & drop your vehicle image here
              </p>
              <p className="text-slate-400 text-sm">
                or click to browse files
              </p>
            </div>
            <p className="text-slate-500 text-xs">
              Supports JPG, PNG, WebP
            </p>
          </div>
        </div>
      ) : (
        /* Preview & Controls */
        <div className="space-y-6">
          {/* Image Preview */}
          <div className="relative group">
            <img
              src={imagePreview}
              alt="Vehicle preview"
              className="w-full max-h-96 object-contain rounded-xl border border-white/10"
            />
            <button
              onClick={onReset}
              className="absolute top-3 right-3 p-2 bg-slate-900/80 hover:bg-red-500/80 rounded-lg transition-colors"
              title="Remove image"
            >
              <FiX className="w-4 h-4" />
            </button>
          </div>

          {/* File Info */}
          {imageFile && (
            <div className="flex items-center gap-3 text-sm text-slate-400">
              <FiImage className="text-cyan-400" />
              <span className="truncate">{imageFile.name}</span>
              <span className="text-slate-600">|</span>
              <span>{formatFileSize(imageFile.size)}</span>
            </div>
          )}

          {/* Settings */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-6 p-4 bg-slate-900/40 rounded-xl border border-white/5">
            {/* Confidence Threshold */}
            <div>
              <label className="block text-sm font-medium text-slate-300 mb-2">
                Confidence Threshold:{' '}
                <span className="text-cyan-400">{confThreshold.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min="0.05"
                max="0.95"
                step="0.05"
                value={confThreshold}
                onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
                className="w-full h-2 bg-slate-700 rounded-full appearance-none cursor-pointer accent-cyan-500"
              />
              <div className="flex justify-between text-xs text-slate-500 mt-1">
                <span>0.05</span>
                <span>0.95</span>
              </div>
            </div>

            {/* VLM Toggle */}
            <div className="flex items-center gap-3">
              <label className="relative inline-flex items-center cursor-pointer">
                <input
                  type="checkbox"
                  checked={runVlm}
                  onChange={(e) => setRunVlm(e.target.checked)}
                  className="sr-only peer"
                />
                <div className="w-11 h-6 bg-slate-700 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-slate-400 after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-cyan-600 peer-checked:after:bg-white" />
              </label>
              <div>
                <span className="text-sm font-medium text-slate-300">VLM Analysis</span>
                <p className="text-xs text-slate-500">Vision-Language Model for detailed descriptions</p>
              </div>
            </div>
          </div>

          {/* Analyze Button */}
          <button
            onClick={onAnalyze}
            disabled={loading}
            className="w-full py-4 px-6 bg-gradient-to-r from-cyan-600 to-teal-600 hover:from-cyan-500 hover:to-teal-500 disabled:from-slate-600 disabled:to-slate-600 disabled:cursor-not-allowed rounded-xl font-semibold text-white text-lg transition-all duration-300 flex items-center justify-center gap-3 shadow-lg shadow-cyan-500/20 hover:shadow-cyan-500/40"
          >
            {loading ? (
              <>
                <svg className="animate-spin h-6 w-6" viewBox="0 0 24 24">
                  <circle
                    className="opacity-25"
                    cx="12" cy="12" r="10"
                    stroke="currentColor"
                    strokeWidth="4"
                    fill="none"
                  />
                  <path
                    className="opacity-75"
                    fill="currentColor"
                    d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
                  />
                </svg>
                Analyzing Damage...
              </>
            ) : (
              <>
                <FiZap className="w-6 h-6" />
                Analyze Damage
              </>
            )}
          </button>
        </div>
      )}
    </div>
  );
}   