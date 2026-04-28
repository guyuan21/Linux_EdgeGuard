// uart4_receiver_example.c
// Standalone receiver example for the next development board.
//
// Build:
//   gcc uart4_receiver_example.c -o uart4_receiver_example
//
// Run:
//   ./uart4_receiver_example /dev/ttyS4
//
// Wire:
//   RV1106 UART4_TX -> receiver UART_RX
//   RV1106 GND      -> receiver GND
//
// Protocol from RV1106:
//   ATTEND|name=<name>|worker_id=<id>|perm=<0/1>|dist=<distance>|time=<YYYY-mm-dd HH:MM:SS>\n

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <unistd.h>

#define DEFAULT_UART_DEV "/dev/ttyS4"
#define LINE_BUF_SIZE    512

typedef struct {
    char name[96];
    int  worker_id;
    int  permission;
    float distance;
    char time[64];
} face_attend_msg_t;

static int open_uart_115200_8n1(const char *dev_path)
{
    int fd = open(dev_path, O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) {
        fprintf(stderr, "open %s failed: %s\n", dev_path, strerror(errno));
        return -1;
    }

    struct termios tty;
    memset(&tty, 0, sizeof(tty));
    if (tcgetattr(fd, &tty) != 0) {
        fprintf(stderr, "tcgetattr failed: %s\n", strerror(errno));
        close(fd);
        return -1;
    }

    cfsetispeed(&tty, B115200);
    cfsetospeed(&tty, B115200);

    tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8;
    tty.c_cflag |= CLOCAL | CREAD;
    tty.c_cflag &= ~(PARENB | PARODD | CSTOPB | CRTSCTS);
    tty.c_iflag &= ~(IGNBRK | IXON | IXOFF | IXANY);
    tty.c_lflag = 0;
    tty.c_oflag = 0;
    tty.c_cc[VMIN] = 0;
    tty.c_cc[VTIME] = 1;

    if (tcsetattr(fd, TCSANOW, &tty) != 0) {
        fprintf(stderr, "tcsetattr failed: %s\n", strerror(errno));
        close(fd);
        return -1;
    }

    tcflush(fd, TCIOFLUSH);
    return fd;
}

static void trim_crlf(char *s)
{
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\r' || s[n - 1] == '\n')) {
        s[n - 1] = '\0';
        n--;
    }
}

static int parse_attend_line(char *line, face_attend_msg_t *msg)
{
    if (!line || !msg) return 0;
    trim_crlf(line);

    char *tok = strtok(line, "|");
    if (!tok || strcmp(tok, "ATTEND") != 0) return 0;

    memset(msg, 0, sizeof(*msg));
    msg->worker_id = -1;
    msg->permission = -1;
    msg->distance = -1.0f;

    while ((tok = strtok(NULL, "|")) != NULL) {
        char *eq = strchr(tok, '=');
        if (!eq) continue;
        *eq = '\0';
        const char *key = tok;
        const char *val = eq + 1;

        if (strcmp(key, "name") == 0) {
            snprintf(msg->name, sizeof(msg->name), "%s", val);
        } else if (strcmp(key, "worker_id") == 0) {
            msg->worker_id = atoi(val);
        } else if (strcmp(key, "perm") == 0) {
            msg->permission = atoi(val);
        } else if (strcmp(key, "dist") == 0) {
            msg->distance = (float)atof(val);
        } else if (strcmp(key, "time") == 0) {
            snprintf(msg->time, sizeof(msg->time), "%s", val);
        }
    }

    return msg->name[0] != '\0' && msg->worker_id >= 0 && msg->time[0] != '\0';
}

static void handle_attend_msg(const face_attend_msg_t *msg)
{
    printf("face attend: name=%s worker_id=%d perm=%d dist=%.3f time=%s\n",
           msg->name, msg->worker_id, msg->permission, msg->distance, msg->time);

    if (msg->permission == 1) {
        // TODO: Open relay, notify main controller, or update local state.
        printf("access action: allow\n");
    } else {
        // TODO: Refuse action or alarm.
        printf("access action: deny\n");
    }
}

int main(int argc, char **argv)
{
    const char *dev_path = (argc >= 2) ? argv[1] : DEFAULT_UART_DEV;
    int fd = open_uart_115200_8n1(dev_path);
    if (fd < 0) return 1;

    printf("receiver ready on %s, 115200-8N1\n", dev_path);

    char line[LINE_BUF_SIZE];
    size_t used = 0;

    while (1) {
        struct pollfd pfd;
        memset(&pfd, 0, sizeof(pfd));
        pfd.fd = fd;
        pfd.events = POLLIN;

        int ret = poll(&pfd, 1, 1000);
        if (ret < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "poll failed: %s\n", strerror(errno));
            break;
        }
        if (ret == 0) continue;
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
            fprintf(stderr, "uart disconnected, revents=0x%x\n", pfd.revents);
            break;
        }
        if ((pfd.revents & POLLIN) == 0) continue;

        char buf[128];
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
            fprintf(stderr, "read failed: %s\n", strerror(errno));
            break;
        }

        for (ssize_t i = 0; i < n; ++i) {
            if (buf[i] == '\n' || buf[i] == '\r') {
                if (used > 0) {
                    line[used] = '\0';
                    char parse_buf[LINE_BUF_SIZE];
                    face_attend_msg_t msg;

                    snprintf(parse_buf, sizeof(parse_buf), "%s", line);
                    if (parse_attend_line(parse_buf, &msg)) {
                        handle_attend_msg(&msg);
                    } else {
                        printf("ignore line: %s\n", line);
                    }
                    used = 0;
                }
                continue;
            }

            if (used + 1 < sizeof(line)) {
                line[used++] = buf[i];
            } else {
                fprintf(stderr, "line too long, drop buffer\n");
                used = 0;
            }
        }
    }

    close(fd);
    return 0;
}
