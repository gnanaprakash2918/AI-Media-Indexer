FROM node:24-alpine@sha256:deb5d6677935319519001805859a80efb24b45a7e9e291f574809f3b938eba6f AS web
WORKDIR /build
COPY apps/web/package*.json ./
RUN --mount=type=tmpfs,target=/root/.npm npm ci --no-audit --no-fund
COPY apps/web/ ./
ARG VITE_PUBLIC_ORIGIN
# Browser tests consume clock samples outside the build context.
RUN npx vite build
FROM nginxinc/nginx-unprivileged:1.29-alpine@sha256:0c79d56aee561a1d81c63f00eee5fb5fe29279560cdc55e91425133104c7fbe6
COPY --from=web /build/dist /usr/share/nginx/html
COPY infra/default.conf /etc/nginx/conf.d/default.conf
USER 101:101
