export const CRIME_CATEGORIES = [
  "Abuse",
  "Assault",
  "Fighting",
  "Robbery",
  "Explosion",
  "Arson",
  "Burglary",
  "RoadAccidents",
  "Shooting",
  "Shoplifting",
  "Stealing",
  "Vandalism",
  "Arrest",
  "NormalVideos",
] as const;

export type CrimeCategory = typeof CRIME_CATEGORIES[number];
