/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  images: {
    remotePatterns: [
      { protocol: 'https', hostname: 'images.gr-assets.com' },
      { protocol: 'http', hostname: 'images.gr-assets.com' }
    ]
  }
}

module.exports = nextConfig











