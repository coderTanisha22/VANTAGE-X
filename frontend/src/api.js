
import axios from 'axios';

export async function analyzeImage(imageFile, confThreshold, runVlm) {
  const formData = new FormData();
  formData.append('file', imageFile);
  formData.append('conf_threshold', confThreshold);
  formData.append('run_vlm', runVlm);

  const response = await axios.post('/api/analyze', formData);
  return response.data;
}

export function getPdfReportUrl(imageId) {
  return `/api/report/${imageId}/pdf`;
}
