
# Build stage
FROM node:20-alpine AS builder

WORKDIR /app

COPY frontend/ ./

# Reinstall dependencies inside Linux
RUN rm -rf node_modules && npm install

RUN npm run build

# Production stage
FROM nginx:alpine

COPY --from=builder /app/dist /usr/share/nginx/html
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
