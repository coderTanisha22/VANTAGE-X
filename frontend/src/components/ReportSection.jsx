import { useState } from 'react';
import { FiFileText, FiDownload, FiCode } from 'react-icons/fi';
import { getPdfReportUrl } from '../api';

export default function ReportSection({ results }) {
  const [activeTab, setActiveTab] = useState('summary');
  const imageId = results?.image_id;
  const report = results?.report || {};
  const summary = report.overall_assessment || {};
  const damageRegions = report.damage_regions || [];
  const textReport = results?.text_report || '';

  const tabs = [
    { id: 'summary', label: 'Summary', icon: FiFileText },
    { id: 'detailed', label: 'Detailed Report', icon: FiFileText },
    { id: 'json', label: 'JSON', icon: FiCode },
  ];

  const handleDownloadJson = () => {
    const blob = new Blob([JSON.stringify(results, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `vantage-x-report-${imageId || 'analysis'}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="bg-slate-800/50 backdrop-blur-sm border border-white/10 rounded-2xl overflow-hidden">
      {/* Tab Bar */}
      <div className="flex border-b border-white/10">
        {tabs.map((tab) => {
          const Icon = tab.icon;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center gap-2 px-5 py-3 text-sm font-medium transition-colors ${
                activeTab === tab.id
                  ? 'text-cyan-400 border-b-2 border-cyan-400 bg-cyan-400/5'
                  : 'text-slate-400 hover:text-white hover:bg-slate-700/30'
              }`}
            >
              <Icon className="w-4 h-4" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Tab Content */}
      <div className="p-6">
        {activeTab === 'summary' && (
          <div className="space-y-4">
            <h3 className="text-white font-semibold mb-4">Damage Assessment Summary</h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <SummaryItem label="Overall Severity" value={summary.overall_severity || 'N/A'} />
              <SummaryItem label="Total Damage Regions" value={damageRegions.length} />
              <SummaryItem label="Repair Urgency" value={summary.repair_urgency || 'N/A'} />
              <SummaryItem label="Damaged" value={summary.is_damaged ? 'Yes' : 'No'} />
            </div>
            {summary.summary && (
              <div className="mt-4 p-4 bg-slate-900/40 rounded-xl border border-white/5">
                <p className="text-xs text-slate-500 mb-1">Description</p>
                <p className="text-sm text-slate-300 leading-relaxed">{summary.summary}</p>
              </div>
            )}
            {damageRegions.length > 0 && (
              <div className="mt-4">
                <p className="text-xs text-slate-500 mb-2">Detected Damage Types</p>
                <div className="flex flex-wrap gap-2">
                  {[...new Set(damageRegions.map((r) => r.damage_type))].map((type) => (
                    <span
                      key={type}
                      className="px-3 py-1 bg-cyan-500/10 border border-cyan-500/20 rounded-full text-xs text-cyan-400 capitalize"
                    >
                      {(type || '').replace(/_/g, ' ').replace(/-/g, ' ')}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {activeTab === 'detailed' && (
          <div>
            <h3 className="text-white font-semibold mb-4">Full Analysis Report</h3>
            {textReport ? (
              <pre className="whitespace-pre-wrap text-sm text-slate-300 leading-relaxed bg-slate-900/40 p-4 rounded-xl border border-white/5 max-h-96 overflow-y-auto">
                {textReport}
              </pre>
            ) : (
              <p className="text-slate-500 text-sm">No detailed report available. Enable VLM analysis for a full report.</p>
            )}
          </div>
        )}

        {activeTab === 'json' && (
          <div>
            <h3 className="text-white font-semibold mb-4">Raw JSON Response</h3>
            <pre className="whitespace-pre-wrap text-xs text-slate-300 leading-relaxed bg-slate-900/60 p-4 rounded-xl border border-white/5 max-h-96 overflow-y-auto font-mono">
              <code>{JSON.stringify(results, null, 2)}</code>
            </pre>
          </div>
        )}
      </div>

      {/* Action Buttons */}
      <div className="flex flex-wrap gap-3 px-6 pb-6">
        {imageId && (
          <a
            href={getPdfReportUrl(imageId)}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 px-4 py-2.5 bg-cyan-600 hover:bg-cyan-500 rounded-lg text-sm font-medium text-white transition-colors"
          >
            <FiDownload className="w-4 h-4" />
            Download PDF Report
          </a>
        )}
        <button
          onClick={handleDownloadJson}
          className="inline-flex items-center gap-2 px-4 py-2.5 bg-slate-700 hover:bg-slate-600 rounded-lg text-sm font-medium text-white transition-colors border border-white/10"
        >
          <FiDownload className="w-4 h-4" />
          Download JSON
        </button>
      </div>
    </div>
  );
}

function SummaryItem({ label, value }) {
  return (
    <div className="p-3 bg-slate-900/40 rounded-lg border border-white/5">
      <p className="text-xs text-slate-500 mb-1">{label}</p>
      <p className="text-white font-medium capitalize">{String(value)}</p>
    </div>
  );
}