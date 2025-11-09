const http = require('http');

const server = http.createServer((req, res) => {
res.writeHead(200, {'Content-Type': 'text/html' });
res.end('<h1>✅ Node.js Server Berhasil!</h1><p>Web development stack ready!</p>');
});
server.listen(3000, () => { console.log('Server running at http://localhost:3000/');
});
