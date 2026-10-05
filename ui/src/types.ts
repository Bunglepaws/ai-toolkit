/**
 * GPU API response
 */

export interface GpuUtilization {
  gpu: number;
  memory: number;
}

export interface GpuMemory {
  total: number;
  free: number;
  used: number;
  // unified memory (e.g. GB10): figures are the system RAM pool the GPU shares
  shared?: boolean;
}

export interface GpuPower {
  draw: number;
  limit: number;
}

export interface GpuClocks {
  graphics: number;
  memory: number;
}

export interface GpuFan {
  speed: number;
}

export interface GpuInfo {
  index: number;
  name: string;
  driverVersion: string;
  temperature: number;
  utilization: GpuUtilization;
  memory: GpuMemory;
  power: GpuPower;
  clocks: GpuClocks;
  fan: GpuFan;
}

export interface CpuInfo {
  name: string;
  cores: number;
  temperature: number;
  totalMemory: number;
  freeMemory: number;
  availableMemory: number;
  currentLoad: number;
}

export interface GPUApiResponse {
  hasNvidiaSmi: boolean;
  isMac: boolean;
  gpus: GpuInfo[];
  error?: string;
}

/**
 * System monitor stream (SSE at /api/monitor)
 */

// Rolling history only logs load + memory; everything else (temps, fans,
// power, clocks) is instantaneous-only via MonitorSample.
export interface MonitorHistoryPoint {
  t: number; // epoch ms
  cpu: { load: number; memUsedMb: number };
  // one entry per GPU, same order as MonitorSample.gpu.gpus (sorted by index)
  gpus: { load: number; memUsedMb: number }[];
}

export interface MonitorSample {
  t: number;
  cpu: CpuInfo | null;
  gpu: GPUApiResponse;
}

export interface MonitorInit extends MonitorSample {
  history: MonitorHistoryPoint[];
}

/**
 * Training configuration
 */

export interface NetworkConfig {
  type: string;
  linear: number;
  linear_alpha: number;
  conv: number;
  conv_alpha: number;
  lokr_full_rank: boolean;
  lokr_factor: number;
  network_kwargs: {
    ignore_if_contains: string[];
  };
  transformer_only?: boolean;
}

export interface SaveConfig {
  dtype: string;
  save_every: number;
  max_step_saves_to_keep: number;
  save_format: string;
  push_to_hub: boolean;
  archive_optimizer?: boolean;
  save_with_step_num?:boolean;
}

export interface DatasetConfig {
  batch_size?: number;
  folder_path: string;
  mask_path: string | null;
  mask_min_value: number;
  default_caption: string;
  trigger_word: string | null;
  caption_ext: string;
  caption_dropout_rate: number;
  shuffle_tokens?: boolean;
  is_reg: boolean;
  network_weight: number;
  cache_latents_to_disk?: boolean;
  resolution: number[];
  controls: string[];
  control_path?: string | null;
  num_frames: number;
  shrink_video_to_frames: boolean;
  do_i2v?: boolean;
  do_audio?: boolean;
  audio_normalize?: boolean;
  audio_preserve_pitch?: boolean;
  fps?: number;
  flip_x: boolean;
  flip_y: boolean;
  num_repeats?: number;
  control_path_1?: string | null;
  control_path_2?: string | null;
  control_path_3?: string | null;
  auto_frame_count?: boolean;
  voice_placeholder_size?: number;
  stop_after_step?: number | null;
}

export interface EMAConfig {
  use_ema: boolean;
  ema_decay: number;
}

export interface ValidationItem {
  image_path: string;
  audio_path?: string;
  caption_path?: string;
  prompt: string;
}

export interface ValidationConfig {
  validation_items: ValidationItem[];
  resolution: number;
  validate_every_n_steps: number;
  validation_sigmas?: number[];
}

export interface TrainConfig {
  batch_size: number;
  bypass_guidance_embedding?: boolean;
  steps: number;
  gradient_accumulation: number;
  train_unet: boolean;
  train_text_encoder: boolean;
  gradient_checkpointing: boolean;
  noise_scheduler: string;
  timestep_type: string;
  content_or_style: string;
  optimizer: string;
  lr: number;
  ema_config?: EMAConfig;
  dtype: string;
  unload_text_encoder: boolean;
  cache_text_embeddings: boolean;
  optimizer_params: {
    weight_decay: number;
  };
  skip_first_sample: boolean;
  force_first_sample: boolean;
  disable_sampling: boolean;
  diff_output_preservation: boolean;
  diff_output_preservation_multiplier: number;
  diff_output_preservation_class: string;
  blank_prompt_preservation?: boolean;
  blank_prompt_preservation_multiplier?: number;
  switch_boundary_every: number;
  loss_type: 'mse' | 'mae' | 'wavelet' | 'stepped';
  do_differential_guidance?: boolean;
  differential_guidance_scale?: number;
  audio_loss_multiplier?: number;
  max_loss?: number | null;
  validation_config?: ValidationConfig;
  combine_datasets?: boolean;
  do_guidance_loss?: boolean;
  guidance_loss_target?: number;
}

export interface QuantizeKwargsConfig {
  exclude: string[];
}

export interface ModelConfig {
  name_or_path: string;
  quantize: boolean;
  quantize_te: boolean;
  qtype: string;
  qtype_te: string;
  quantize_kwargs?: QuantizeKwargsConfig;
  arch: string;
  low_vram: boolean;
  model_kwargs: { [key: string]: any };
  layer_offloading?: boolean;
  layer_offloading_transformer_percent?: number;
  layer_offloading_text_encoder_percent?: number;
  assistant_lora_path?: string;
  gemma_api_key?: string;
  use_gemma_api?: boolean;
  cache_quantized_model?: boolean;
  extras_name_or_path?: string;
  te_name_or_path?: string;
  unconditional_lora_path?: string;
  compile?: boolean;
  block_compile?: boolean;
  compile_mode?: 'default' | 'max-autotune' | 'fastest';
  compile_fullgraph?: boolean;
  compile_dynamic?: boolean;
  cache_size_limit?: number;
  spatial_upscaler_path?: string;
}

export interface SampleItem {
  prompt: string;
  width?: number;
  height?: number;
  neg?: string;
  seed?: number;
  guidance_scale?: number;
  sample_steps?: number;
  fps?: number;
  num_frames?: number;
  duration?: number;
  ctrl_img?: string | null;
  ctrl_idx?: number;
  network_multiplier?: number;
  ctrl_img_1?: string | null;
  ctrl_img_2?: string | null;
  ctrl_img_3?: string | null;
}

export interface SampleConfig {
  sampler: string;
  sample_every: number;
  sample_start_step: number;
  width: number;
  height: number;
  prompts?: string[];
  samples: SampleItem[];
  neg: string;
  seed: number;
  walk_seed: boolean;
  guidance_scale: number;
  sample_steps: number;
  num_frames: number;
  fps: number;
  // Sample length in seconds. UI-facing source of truth for video samples;
  // num_frames is derived from it (snapped to the model's frame grid) and
  // remains what the trainer reads. Absent on jobs created before this existed.
  duration?: number;
  // LoRA applied only during sampling (not training). WAN 2.2 uses path + path_2 for two-stage LightX2V.
  sample_lora_path?: string | null;
  sample_lora_path_2?: string | null;
  sample_lora_strength?: number;
  sample_lora_strength_2?: number;
  format?: 'jpg' | 'png' | 'webp';
}

export interface LoggingConfig {
  log_every: number;
  use_ui_logger: boolean;
}

export interface SliderConfig {
  guidance_strength?: number;
  anchor_strength?: number;
  positive_prompt?: string;
  negative_prompt?: string;
  target_class?: string;
  anchor_class?: string | null;
}

export interface VoiceCloneConfig {
  enabled: boolean;
  mode: 'clone' | 'design';
  reference_path: string;
  reference_text: string;
  instruct: string;
  voice_seed_path: string;
  target_dataset: string;
  target_seconds: number;
  duration_mix: 'long' | 'even' | 'short';
  voice_description: string;
  trigger_word: string;
  dialogue: string[];
  backend: string;
  seed: number;
  // nonce, not a boolean -- a checkbox would re-run on every resume
  regenerate_token: string;
}

export interface ProcessConfig {
  type: string;
  sqlite_db_path?: string;
  training_folder: string;
  performance_log_every: number;
  trigger_word: string | null;
  device: string;
  network?: NetworkConfig;
  slider?: SliderConfig;
  save: SaveConfig;
  datasets: DatasetConfig[];
  train: TrainConfig;
  logging: LoggingConfig;
  model: ModelConfig;
  sample: SampleConfig;
  voice_clone?: VoiceCloneConfig;
}

export interface ConfigObject {
  name: string;
  process: ProcessConfig[];
}

export interface MetaConfig {
  name: string;
  version: string;
}

export interface JobConfig {
  job: string;
  config: ConfigObject;
  meta: MetaConfig;
}

// A LoRA published on the hub, offered for a specific model option. `path` is a
// 'org/repo/path_to/file.safetensors' reference; the backend looks for it under
// the models folder first and downloads it into MODELS_PATH/loras if missing.
export interface CloudLora {
  path: string;
  name: string;
  description?: string;
}

export interface CaptionLora {
  path: string;
  name: string;
  strength: number;
}

export interface CaptionProcessConfig {
  type: string;
  sqlite_db_path?: string;
  device: string;
  caption: {
    model_name_or_path: string;
    model_name_or_path2?: string;
    dtype: string;
    quantize: boolean;
    qtype: string;
    low_vram: boolean;
    extensions: string[];
    path_to_caption: string | string[];
    recaption: boolean;
    compile?: boolean;
    caption_prompt?: string;
    max_res?: number;
    max_new_tokens?: number;
    fixed_caption?: string;
    caption_format?: string;
    extract_vocals_before_transcribe?: boolean;
    keep_timestamps?: boolean;
    caption_extension?: string;
    thinking?: boolean;
    batch_size?: number;
    layer_offloading?: boolean;
    layer_offloading_percent?: number;
    loras?: CaptionLora[];
  }
}

export interface CaptionConfigObject {
  name: string;
  process: CaptionProcessConfig[];
}

export interface CaptionJobConfig {
  job: string;
  config: CaptionConfigObject;
}

export interface ConfigDoc {
  title: string | React.ReactNode;
  description: React.ReactNode;
}

export interface SelectOption {
  readonly value: string;
  readonly label: string;
}
export interface GroupedSelectOption {
  readonly label: string;
  readonly options: SelectOption[];
}

export type JobStatus = 'queued' | 'running' | 'stopping' | 'stopped' | 'completed' | 'error';
