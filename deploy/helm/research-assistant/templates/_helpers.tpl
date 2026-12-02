{{- define "ra.name" -}}
{{- .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "ra.fullname" -}}
{{- if contains .Chart.Name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "ra.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{ include "ra.selectorLabels" . }}
{{- end -}}

{{- define "ra.selectorLabels" -}}
app.kubernetes.io/name: {{ include "ra.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "ra.image" -}}
{{ .Values.image.repository }}:{{ .Values.image.tag | default .Chart.AppVersion }}
{{- end -}}

{{- define "ra.secretName" -}}
{{- .Values.llm.existingSecret | default (printf "%s-llm" (include "ra.fullname" .)) -}}
{{- end -}}

{{- define "ra.llmBaseUrl" -}}
{{- if .Values.llm.baseUrl -}}
{{ .Values.llm.baseUrl }}
{{- else if .Values.ollama.enabled -}}
http://{{ include "ra.fullname" . }}-ollama:11434/v1
{{- end -}}
{{- end -}}

{{/* Environment shared by the API and the indexer. */}}
{{- define "ra.env" -}}
- name: RA_DATA_DIR
  value: /app/data
{{- with (include "ra.llmBaseUrl" .) }}
- name: OPENAI_BASE_URL
  value: {{ . | quote }}
{{- end }}
{{- with .Values.otlpEndpoint }}
- name: RA_OTLP_ENDPOINT
  value: {{ . | quote }}
{{- end }}
{{- if or .Values.llm.apiKey .Values.llm.existingSecret }}
- name: OPENAI_API_KEY
  valueFrom:
    secretKeyRef:
      name: {{ include "ra.secretName" . }}
      key: OPENAI_API_KEY
{{- end }}
{{- end -}}
