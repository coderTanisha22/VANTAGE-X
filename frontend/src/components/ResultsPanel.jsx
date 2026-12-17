import { FiAlertTriangle, FiCheckCircle, FiClock, FiLayers } from 'react-icons/fi';

const SEVERITY_CONFIG = {
  none: { color: '#22c55e', bg: 'bg-green-500/10', border: 'border-green-500/30', text: 'text-green-400', label: 'None' },
  minor: { color: '#eab308', bg: 'bg-yellow-500/10', border: 'border-yellow-500/30', text: 'text-yellow-400', label: 'Minor' },
  moderate: { color: '#f97316', bg: 'bg-orange-500/10', border: 'border-orange-500/30', text: 'text-orange-400', label: 'Moderate' },
  severe: { color: '#ef4444', bg: 'bg-red-500/10', border: 'border-red-500/30', text: 'text-red-400', label: 'Severe' },
  // Damage was found but not graded (VLM off or unavailable).
  unknown: { color: '#94a3b8', bg: 'bg-slate-500/10', border: 'border-slate-500/30', text: 'text-slate-300', label: 'Not assessed' },
};

// Keys must match the detector's damage_type strings (see models/yolo_detector.py
// VEHIDE_CLASSES); colours mirror the backend palette in utils/visualization.py.
const DAMAGE_TYPE_COLORS = {
  dent: '#ffa500',
  scratch: '#ffff00',
  'broken glass': '#4682b4',
  'lost parts': '#dc143c',
  punctured: '#9400d3',
  torn: '#ff6347',
  'broken lights': '#00ced1',
  unknown: '#c8c8c8',
};

export default function ResultsPanel({ results, imagePreview }) {
  const report = results?.report || {};
  const summary = report.overall_assessment || {};
  const severity = (summary.overall_severity || 'none').toLowerCase();
  const sevConfig = SEVERITY_CONFIG[severity] || SEVERITY_CONFIG.unknown;
  const imageId = results?.image_id;
  const damageRegions = report.damage_regions || [];
  const processingTime = report.processing_times?.total_s;

  // Count damage types
  const typeCounts = {};
  damageRegions.forEach((r) => {
    const t = r.damage_type || 'unknown';
    typeCounts[t] = (typeCounts[t] || 0) + 1;
  });

  return (
    <div className="space-y-6">
      <h2 className="text-lg font-semibold text-white flex items-center gap-2">
        <FiLayers className="text-cyan-400" />
        Analysis Results
      </h2>

      {/* Image Comparison */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="bg-slate-800/50 backdrop-blur-sm border border-white/10 rounded-xl p-4">
          <p className="text-sm text-slate-400 mb-3 font-medium">Original Image</p>
          <img
            src={imagePreview}
            alt="Original"
            className="w-full rounded-lg object-contain max-h-80"
          />
        </div>
        <div className="bg-slate-800/50 backdrop-blur-sm border border-white/10 rounded-xl p-4">
          <p className="text-sm text-slate-400 mb-3 font-medium">Annotated Result</p>
          {imageId ? (
            <img
              src={results?.annotated_image_url}
              alt="Annotated"
              className="w-full rounded-lg object-contain max-h-80"
            />
          ) : (
            <div className="w-full h-80 flex items-center justify-center text-slate-500 text-sm">
              No annotated image available
            </div>
          )}
        </div>
      </div>

      {/* Summary Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        {/* Overall Severity */}
        <div className={`${sevConfig.bg} border ${sevConfig.border} rounded-xl p-4 text-center`}>
          <FiAlertTriangle className={`w-6 h-6 mx-auto mb-2 ${sevConfig.text}`} />
          <p className="text-xs text-slate-400 mb-1">Overall Severity</p>
          <p className={`text-xl font-bold ${sevConfig.text}`}>
            {sevConfig.label}
          </p>
        </div>

        {/* Damage Regions */}
        <div className="bg-slate-800/50 border border-white/10 rounded-xl p-4 text-center">
          <FiLayers className="w-6 h-6 mx-auto mb-2 text-cyan-400" />
          <p className="text-xs text-slate-400 mb-1">Damage Regions</p>
          <p className="text-xl font-bold text-white">{damageRegions.length}</p>
        </div>

        {/* Repair Urgency */}
        <div className="bg-slate-800/50 border border-white/10 rounded-xl p-4 text-center">
          {severity === 'none' ? (
            <FiCheckCircle className="w-6 h-6 mx-auto mb-2 text-green-400" />
          ) : (
            <FiAlertTriangle className="w-6 h-6 mx-auto mb-2 text-orange-400" />
          )}
          <p className="text-xs text-slate-400 mb-1">Repair Urgency</p>
          <p className="text-xl font-bold text-white">
            {summary.repair_urgency || (severity === 'none' ? 'None' : 'Assess')}
          </p>
        </div>

        {/* Processing Time */}
        <div className="bg-slate-800/50 border border-white/10 rounded-xl p-4 text-center">
          <FiClock className="w-6 h-6 mx-auto mb-2 text-teal-400" />
          <p className="text-xs text-slate-400 mb-1">Processing Time</p>
          <p className="text-xl font-bold text-white">
            {processingTime != null ? `${processingTime.toFixed(1)}s` : '--'}
          </p>
        </div>
      </div>

      {/* Damage Type Breakdown */}
      {Object.keys(typeCounts).length > 0 && (
        <div className="bg-slate-800/50 backdrop-blur-sm border border-white/10 rounded-xl p-4">
          <p className="text-sm text-slate-400 mb-3 font-medium">Damage Type Breakdown</p>
          <div className="flex flex-wrap gap-2">
            {Object.entries(typeCounts).map(([type, count]) => {
              const color = DAMAGE_TYPE_COLORS[type] || '#94a3b8';
              return (
                <span
                  key={type}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-sm font-medium border"
                  style={{
                    backgroundColor: color + '15',
                    borderColor: color + '40',
                    color: color,
                  }}
                >
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{ backgroundColor: color }}
                  />
                  {type.replace(/_/g, ' ').replace(/-/g, ' ')}
                  <span className="ml-1 text-xs opacity-70">x{count}</span>
                </span>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}