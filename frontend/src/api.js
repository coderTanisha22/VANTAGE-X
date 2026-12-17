
import axios from 'axios';

const API_BASE = '/api';

export async function analyzeImage(imageFile, confThreshold = 0.25, runVlm = true) {
  const formData = new FormData();
  formData.append('file', imageFile);
  formData.append('conf_threshold', confThreshold);
  formData.append('run_vlm', runVlm);

  const response = await axios.post(`${API_BASE}/analyze`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
}

export function getAnnotatedImageUrl(imageId) {
  return `${API_BASE}/static/results/${imageId}_annotated.jpg`;
}

export function getOriginalImageUrl(imageId) {
  return `${API_BASE}/static/uploads/${imageId}.jpg`;
}

export function getPdfReportUrl(imageId) {
  return `${API_BASE}/report/${imageId}/pdf`;
}