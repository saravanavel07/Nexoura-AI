interface NexoraLogoProps {
  size?: number;
  className?: string;
}

export function NexoraLogo({ size = 32, className = '' }: NexoraLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      {/* Outer precision hexagonal frame */}
      <path
        d="M20 3L35 11.5V28.5L20 37L5 28.5V11.5L20 3Z"
        stroke="#26343C"
        strokeWidth="1.5"
        fill="#111820"
      />
      {/* Left ascending vector facet */}
      <path
        d="M11.5 26.5V13.5L20 18.5V31.5L11.5 26.5Z"
        fill="#16C784"
        fillOpacity="0.92"
      />
      {/* Right intersecting signal facet */}
      <path
        d="M28.5 13.5V26.5L20 21.5V8.5L28.5 13.5Z"
        fill="#268BFF"
        fillOpacity="0.92"
      />
      {/* Central geometric node bridge */}
      <path
        d="M15.5 16L24.5 24"
        stroke="#F1F5F9"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <circle cx="15.5" cy="16" r="1.75" fill="#F1F5F9" />
      <circle cx="24.5" cy="24" r="1.75" fill="#F1F5F9" />
    </svg>
  );
}
