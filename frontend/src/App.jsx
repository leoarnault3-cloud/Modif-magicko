import React, {useState} from "react";
import axios from "axios";

export default function App(){
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [resultUrl, setResultUrl] = useState(null);
  const [jobId, setJobId] = useState(null);
  const [loading, setLoading] = useState(false);
  const [mode, setMode] = useState("auto"); // auto, onnx, torch, fast
  const [processingInfo, setProcessingInfo] = useState(null);

  const backendBase = import.meta.env.VITE_BACKEND_BASE || "http://localhost:8000";

  function onFileChange(e){
    const f = e.target.files[0];
    if(!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResultUrl(null);
    setJobId(null);
    setProcessingInfo(null);
  }

  async function upload(){
    if(!file) return;
    setLoading(true);
    const fd = new FormData();
    fd.append("file", file);
    try{
      const r = await axios.post(`${backendBase}/api/remove-makeup?mode=${encodeURIComponent(mode)}&target_size=256`, fd, { headers: {"Content-Type": "multipart/form-data"} });
      setJobId(r.data.job_id);
      setResultUrl(backendBase + r.data.download_url);
      setProcessingInfo({
        processing_seconds: r.data.processing_seconds,
        mode_requested: r.data.mode_requested,
        tried_backends: r.data.tried_backends
      });
    }catch(err){
      alert("Erreur: " + (err.response?.data?.detail || err.message));
    }finally{
      setLoading(false);
    }
  }

  return (
    <div className="container">
      <h2>Prototype: Remove Makeup</h2>
      <p>Upload a portrait photo. The result will be available for 10 minutes.</p>

      <div style={{marginBottom: 10}}>
        <label style={{marginRight:8}}>Mode:</label>
        <select value={mode} onChange={e => setMode(e.target.value)}>
          <option value="auto">Auto (prefer ONNX quant → torch → heuristic)</option>
          <option value="onnx">Force ONNX (requires beautygan.quant.onnx & onnxruntime)</option>
          <option value="torch">Force Torch (requires beautygan.pth)</option>
          <option value="fast">Fast heuristic (lower quality)</option>
        </select>
      </div>

      <input type="file" accept="image/*" onChange={onFileChange} />
      {preview && (
        <>
          <div>
            <h4>Original</h4>
            <img src={preview} alt="preview" className="preview" />
          </div>
          <div style={{marginTop:10}}>
            <button className="btn" onClick={upload} disabled={loading}>{loading ? "Processing..." : "Remove Makeup"}</button>
          </div>
        </>
      )}

      {processingInfo && (
        <div style={{marginTop:12}}>
          <strong>Info:</strong>
          <div>Mode requested: {processingInfo.mode_requested}</div>
          <div>Backends tried: {Array.isArray(processingInfo.tried_backends) ? processingInfo.tried_backends.join(", ") : String(processingInfo.tried_backends)}</div>
          <div>Processing time (seconds): {Number(processingInfo.processing_seconds).toFixed(2)}</div>
        </div>
      )}

      {resultUrl && (
        <div style={{marginTop:20}}>
          <h4>Result (download available for 10 minutes)</h4>
          <a href={resultUrl} target="_blank" rel="noreferrer">Open result</a>
          <div style={{marginTop:10}}>
            <img src={resultUrl} alt="result" className="preview" />
          </div>
        </div>
      )}
    </div>
  );
}