import type { Config } from "tailwindcss";
import tailwindcssAnimate from "tailwindcss-animate";

export default {
  darkMode: ["class"],
  content: ["./pages/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}", "./app/**/*.{ts,tsx}", "./src/**/*.{ts,tsx}"],
  prefix: "",
  theme: {
    container: {
      center: true,
      padding: "2rem",
      screens: {
        "2xl": "1400px",
      },
    },
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        mono: ["'JetBrains Mono'", "ui-monospace", "monospace"],
      },
      colors: {
        // Phase 8 control-room console (approved mockup 2026-12-06); severity red / amber / green
        // Phase 8.6: every console colour is a CSS variable (src/index.css), dark by default, html.light = light theme
        cc: {
          bg: "var(--cc-bg)",
          panel: "var(--cc-panel)",
          nav: "var(--cc-nav)",
          well: "var(--cc-well)",
          line: "var(--cc-line)",
          line2: "var(--cc-line2)",
          row: "var(--cc-row)",
          text: "var(--cc-text)",
          hi: "var(--cc-hi)",
          soft: "var(--cc-soft)",
          dim: "var(--cc-dim)",
          faint: "var(--cc-faint)",
          accent: "var(--cc-accent)",
          active: "var(--cc-active)",
          activeline: "var(--cc-activeline)",
          red: "var(--cc-red)",
          amber: "var(--cc-amber)",
          green: "var(--cc-green)",
          button: "var(--cc-button)",
          chip: "var(--cc-chip)",
          track: "var(--cc-track)",
          frame: "var(--cc-frame)",
          btnline: "var(--cc-btnline)",
          btntext: "var(--cc-btntext)",
          dangerline: "var(--cc-dangerline)",
          dangertext: "var(--cc-dangertext)",
          alarm: "var(--cc-alarm)",
          badgeink: "var(--cc-badgeink)",
          selected: "var(--cc-selected)",
          selectedline: "var(--cc-selectedline)",
          modetag: "var(--cc-modetag)",
          droparea: "var(--cc-droparea)",
          barlow: "var(--cc-barlow)",
          bartop: "var(--cc-bartop)",
          barother: "var(--cc-barother)",
          ring: "var(--cc-ring)",
          neutral: "var(--cc-neutral)",
        },
        border: "hsl(var(--border))",
        input: "hsl(var(--input))",
        ring: "hsl(var(--ring))",
        background: "hsl(var(--background))",
        foreground: "hsl(var(--foreground))",
        primary: {
          DEFAULT: "hsl(var(--primary))",
          foreground: "hsl(var(--primary-foreground))",
        },
        secondary: {
          DEFAULT: "hsl(var(--secondary))",
          foreground: "hsl(var(--secondary-foreground))",
        },
        destructive: {
          DEFAULT: "hsl(var(--destructive))",
          foreground: "hsl(var(--destructive-foreground))",
        },
        success: {
          DEFAULT: "hsl(var(--success))",
          foreground: "hsl(var(--success-foreground))",
        },
        alert: {
          DEFAULT: "hsl(var(--alert))",
          foreground: "hsl(var(--alert-foreground))",
        },
        muted: {
          DEFAULT: "hsl(var(--muted))",
          foreground: "hsl(var(--muted-foreground))",
        },
        accent: {
          DEFAULT: "hsl(var(--accent))",
          foreground: "hsl(var(--accent-foreground))",
        },
        popover: {
          DEFAULT: "hsl(var(--popover))",
          foreground: "hsl(var(--popover-foreground))",
        },
        card: {
          DEFAULT: "hsl(var(--card))",
          foreground: "hsl(var(--card-foreground))",
        },
        sidebar: {
          DEFAULT: "hsl(var(--sidebar-background))",
          foreground: "hsl(var(--sidebar-foreground))",
          primary: "hsl(var(--sidebar-primary))",
          "primary-foreground": "hsl(var(--sidebar-primary-foreground))",
          accent: "hsl(var(--sidebar-accent))",
          "accent-foreground": "hsl(var(--sidebar-accent-foreground))",
          border: "hsl(var(--sidebar-border))",
          ring: "hsl(var(--sidebar-ring))",
        },
      },
      borderRadius: {
        lg: "var(--radius)",
        md: "calc(var(--radius) - 2px)",
        sm: "calc(var(--radius) - 4px)",
      },
      keyframes: {
        "accordion-down": {
          from: { height: "0" },
          to: { height: "var(--radix-accordion-content-height)" },
        },
        "accordion-up": {
          from: { height: "var(--radix-accordion-content-height)" },
          to: { height: "0" },
        },
        float: {
          "0%, 100%": { transform: "translateY(0px)" },
          "50%": { transform: "translateY(-10px)" },
        },
        "pulse-soft": {
          "0%, 100%": { opacity: "1" },
          "50%": { opacity: "0.65" },
        },
      },
      animation: {
        "accordion-down": "accordion-down 0.2s ease-out",
        "accordion-up": "accordion-up 0.2s ease-out",
        float: "float 6s ease-in-out infinite",
        "pulse-soft": "pulse-soft 1.8s ease-in-out infinite",
      },
    },
  },
  plugins: [tailwindcssAnimate],
} satisfies Config;
