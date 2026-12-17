import { useState } from 'react';
import { FiChevronDown, FiChevronUp, FiTarget } from 'react-icons/fi';

const SEVERITY_COLORS = {
  none: 'text-green-400',
  minor: 'text-yellow-400',
  moderate: 'text-orange-400',
  severe: 'text-red-400',
};

export default function DamageDetails({ results }) {
  const damageRegions = results?.report?.damage_regions || [];
  const [expandedIndex, setExpandedIndex] = useState(null);

  if (damageRegions.length === 0) return null;

  const toggle = (i) => setExpandedIndex(expandedIndex === i ? null : i);

  return (
    <div className="space-y-4">
      <h2 className="text-lg font-semibold text-white flex items-center gap-2">
        <FiTarget className="text-cyan-400" />
        Damage Region Details
      </h2>

      <div className="space-y-3">
        {damageRegions.map((region, idx) => {
          const isOpen = expandedIndex === idx;
          const severity = (region.severity || 'none').toLowerCase();
          const sevClass = SEVERITY_COLORS[severity] || 'text-slate-400';
          const confidence = region.detection?.score || region.vlm_confidence || 0;
          const maskArea = region.segmentation?.mask_area_pct;

          return (
            <div
              key={idx}
              className="bg-slate-800/50 backdrop-blur-sm border border-white/10 rounded-xl overflow-hidden transition-all duration-200"
            >
              {/* Header */}
              <button
                onClick={() => toggle(idx)}
                className="w-full px-5 py-4 flex items-center justify-between text-left hover:bg-slate-700/30 transition-colors"
              >
                <div className="flex items-center gap-3">
                  <span className="text-sm font-mono text-slate-500">#{idx + 1}</span>
                  <span className="font-medium text-white capitalize">
                    {(region.damage_type || 'Unknown').replace(/_/g, ' ').replace(/-/g, ' ')}
                  </span>
                  <span className={`text-sm font-medium ${sevClass} capitalize`}>
                    {severity}
                  </span>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-sm text-slate-400">
                    {(confidence * 100).toFixed(0)}%
                  </span>
                  {isOpen ? (
                    <FiChevronUp className="w-4 h-4 text-slate-400" />
                  ) : (
                    <FiChevronDown className="w-4 h-4 text-slate-400" />
                  )}
                </div>
              </button>

              {/* Expanded Content */}
              {isOpen && (
                <div className="px-5 pb-5 space-y-4 border-t border-white/5 pt-4">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <DetailRow label="Damage Type" value={(region.damage_type || 'N/A').replace(/_/g, ' ')} />
                    <DetailRow label="Location" value={region.location || 'N/A'} />
                    <DetailRow label="Severity" value={severity} className={sevClass} />
                    <DetailRow
                      label="Mask Area"
                      value={maskArea != null ? `${maskArea.toFixed(2)}%` : 'N/A'}
                    />
                  </div>

                  {region.description && (
                    <div>
                      <p className="text-xs text-slate-500 mb-1">Description</p>
                      <p className="text-sm text-slate-300">{region.description}</p>
                    </div>
                  )}

                  {/* Confidence Bar */}
                  <div>
                    <div className="flex justify-between text-xs text-slate-400 mb-1">
                      <span>Detection Confidence</span>
                      <span>{(confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full h-2 bg-slate-700 rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-500"
                        style={{
                          width: `${confidence * 100}%`,
                          background: confidence > 0.7
                            ? '#22c55e'
                            : confidence > 0.4
                            ? '#eab308'
                            : '#ef4444',
                        }}
                      />
                    </div>
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function DetailRow({ label, value, className = 'text-white' }) {
  return (
    <div>
      <p className="text-xs text-slate-500 mb-0.5">{label}</p>
      <p className={`text-sm font-medium capitalize ${className}`}>{value}</p>
    </div>
  );
}